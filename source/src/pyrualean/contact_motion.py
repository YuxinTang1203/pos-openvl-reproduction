"""RGB feature displacement and kinematic checks for close-contact motions."""
import cv2
import numpy as np

from .hosts import robodojo_sight as sight, robodojo_tools as tools


def feasible_params(arm_state, xyz, params):
    arm, q = params["arm"], arm_state.joints
    _, (pitch, yaw, roll) = tools._target(arm, q, xyz, params["pitch"], params["yaw"], params["roll"])
    for dp, dy in ((0, 0), (-12, 0), (12, 0), (-24, 0), (0, 30), (0, -30), (0, 90)):
        angle = float(np.clip(pitch + dp, -90., 90.))
        target, _ = tools._target(arm, q, xyz, angle, yaw + dy, roll)
        ways, _, error, note = tools._plan(arm, q, target, "auto", {arm: q})
        if ways and not error and not note:
            return dict(params, pitch=angle, yaw=yaw + dy, roll=roll, path="auto")
    return params


def frame(primitives):
    obs = tools._obs(primitives)
    gray = cv2.cvtColor(obs["vision"]["cam_head"]["color"], cv2.COLOR_RGB2GRAY)
    robot = sight.robot_pixels(sight.head_view(), tools._shown(obs), own=None, scale=1., between=False)
    return obs, gray, robot


def begin_track(primitives, xyz, kind):
    obs, gray, robot = frame(primitives)
    r, c, depth = sight.head_view().project(xyz)
    r, c = int(round(float(r))), int(round(float(c)))
    if depth <= 0 or not (0 <= r < gray.shape[0] and 0 <= c < gray.shape[1]) or robot[r,c]:
        return None
    seg = primitives.sam3_client.segment(obs["vision"]["cam_head"]["color"], point=[r,c], min_score=.2)
    if not seg.found:
        return None
    mask = np.asarray(seg.mask, bool)
    if mask.shape != gray.shape or not mask[r,c] or mask.mean() > .10:
        return None
    if kind == "press":
        # Track features on the contacted face. A stationary surround can share the SAM mask.
        image = np.ascontiguousarray(obs["vision"]["cam_head"]["color"][..., :3], dtype=np.uint8)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(float)
        patch = lab[max(0,r-2):r+3,max(0,c-2):c+3]
        color = np.median(patch.reshape(-1,3), axis=0)
        mask = mask & (np.linalg.norm(lab-color, axis=2) < 35.)
    mask = cv2.erode(mask.astype("uint8"), np.ones((3,3), "uint8")).astype(bool) & ~robot
    points = cv2.goodFeaturesToTrack(gray, 64, .008, 2, mask=mask.astype("uint8"))
    return (gray, points) if points is not None and len(points) >= 3 else None


def displacement(primitives, track):
    if track is None:
        return None
    _, gray, robot = frame(primitives)
    first, points = track
    last, ok, _ = cv2.calcOpticalFlowPyrLK(first, gray, points, None)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, first, last, None)
    a, b = points[:,0], last[:,0]
    keep = ok.ravel().astype(bool) & valid.ravel().astype(bool) & (np.linalg.norm(back[:,0]-a, axis=1) < 1.)
    x, y = np.rint(b).astype(int).T
    keep &= (x >= 0) & (x < gray.shape[1]) & (y >= 0) & (y < gray.shape[0])
    keep &= ~robot[np.clip(y,0,gray.shape[0]-1), np.clip(x,0,gray.shape[1]-1)]
    delta = (b-a)[keep]
    if len(delta) < 3:
        return None
    middle = np.median(delta, axis=0)
    return middle if np.median(np.linalg.norm(delta-middle, axis=1)) < 1.5 else None


def projected_shift(point, motion):
    view = sight.head_view()
    a, b = (view.project(p) for p in (point, point+motion))
    return np.array([b[1]-a[1], b[0]-a[0]])


def event_status(kind, point, down, after, travel):
    if after is None:
        return "unknown"
    if kind == "grasp":
        expected = projected_shift(point, travel)
        length = np.linalg.norm(expected)
        if length < 3:
            return "unknown"
        return "confirmed" if np.linalg.norm(after-expected) < max(2., .3*length) else "contradicted"
    if down is None:
        return "unknown"
    axis = projected_shift(point, np.array([0.,0.,-.01]))
    unit = axis / max(np.linalg.norm(axis), 1e-8)
    stroke = float(down @ unit)
    if stroke < 1.5 or np.linalg.norm(down-stroke*unit) > max(1.5,.5*stroke):
        return "unknown"
    return "confirmed" if np.linalg.norm(after) < max(1.,.3*stroke) else "contradicted"


class SurfaceTrack:
    """Compare visible surface pixels during contact with their precontact appearance."""
    def __init__(self, image, mask, point, kind, robot):
        self.point = np.asarray(point, float)
        self.kind = kind
        self.last = {}
        self.peak = 0.
        self.previous = 0.
        self.current = None
        self.origin = None
        self.follow_frames = 0
        self.last_support_shift = None
        self.reference = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        self.mask = np.asarray(mask, bool)
        self.valid = np.count_nonzero(self.mask & ~robot) >= 12 and self.mask.sum() <= .1*self.mask.size
        if not self.valid:
            return
        y,x = np.where(self.mask)
        self.box = (x.min(),y.min(),x.max()+1,y.max()+1)
        self.color = np.median(self.reference[self.mask].astype(float), axis=0)
        self.axis = projected_shift(self.point, np.array([0.,0.,-.01]))
        self.axis /= max(np.linalg.norm(self.axis),1e-8)
        self.origin = self.edge(self.reference, initial=True)
        self.image = image
        self.initial_image = image.copy()
        self.yy,self.xx = np.where(self.mask)
        view = sight.head_view()
        xy, visible = view.on_plane(self.yy, self.xx, self.point[2])
        self.yy, self.xx = self.yy[visible], self.xx[visible]
        self.surface_points = np.column_stack((xy[visible], np.full(visible.sum(), self.point[2])))

    def edge(self, lab, initial=False):
        x,y,X,Y = self.box
        x,y,X,Y = max(0,x-8),max(0,y-8),min(lab.shape[1],X+8),min(lab.shape[0],Y+8)
        region = lab[y:Y,x:X].astype(float)
        good = np.linalg.norm(region-self.color,axis=2)<23.
        if initial:
            good &= self.mask[y:Y,x:X]
        n, labels, stats, _ = cv2.connectedComponentsWithStats(good.astype("uint8"))
        if n<=1:
            return None
        overlap = np.bincount(labels[self.mask[y:Y,x:X]], minlength=n)
        i = 1+np.argmax(overlap[1:])
        if overlap[i]<max(8,.08*self.mask.sum()):
            return None
        yy,xx=np.where(labels==i)
        if stats[i,cv2.CC_STAT_AREA]>1.8*self.mask.sum():
            return None
        return float(np.percentile((xx+x)*self.axis[0]+(yy+y)*self.axis[1],97))

    def update(self, image, lift_travel=None):
        if not self.valid:
            return
        self.image = image
        lab = cv2.cvtColor(image,cv2.COLOR_RGB2LAB)
        edge = self.edge(lab) if self.origin is not None else None
        self.current = None if edge is None else edge-self.origin
        if self.current is not None:
            self.peak = max(self.peak,min(self.previous,self.current))
        self.previous = self.current if self.current is not None else 0.
        self.last = {"edge_delta_px": self.current,"sustained_peak_px":self.peak}
        if lift_travel is not None:
            vote = self.follow_vote(lift_travel)
            shift = projected_shift(self.point, lift_travel)
            follows = self.last.get("follows", 0.)
            stays = self.last.get("stays", 1.)
            if vote == "contradicted":
                self.follow_frames = 0
                self.last_support_shift = None
            elif follows > .20 and follows - stays > .10 and (
                    self.last_support_shift is None or np.linalg.norm(shift-self.last_support_shift) >= 3.):
                # Require support at distinct gripper positions, with a stronger
                # appearance test at the endpoint to avoid accepting a later slip.
                self.follow_frames += 1
                self.last_support_shift = shift
            self.last["support_positions"] = self.follow_frames

    def status(self, kind, travel):
        if not self.valid:
            return "unknown"
        if kind=="press":
            if self.current is None or self.peak<1.5:
                return "unknown"
            return "confirmed" if abs(self.current)<max(1.,.3*self.peak) else "contradicted"
        vote = self.follow_vote(travel)
        return "unknown" if vote=="confirmed" and self.follow_frames<2 else vote

    def follow_vote(self, travel):
        shift=projected_shift(self.point,travel)
        if np.linalg.norm(shift)<4:
            return "unknown"
        # Compare textured target pixels at their predicted new location and their
        # old location. Use the pre-action background to exclude lookalike pixels.
        yy,xx=self.yy,self.xx
        row,col,_=sight.head_view().project(self.surface_points+travel)
        x,y=np.rint(col).astype(int),np.rint(row).astype(int)
        inside=(x>=0)&(x<self.image.shape[1])&(y>=0)&(y<self.image.shape[0])
        x,y,xx,yy=(a[inside] for a in (x,y,xx,yy))
        if len(x)<12:
            return "unknown"
        initial=self.initial_image.astype(float)
        final=self.image.astype(float)
        ref=initial[yy,xx]
        distinct=np.linalg.norm(initial[y,x]-ref,axis=1)>45.
        if distinct.sum()<12:
            return "unknown"
        follows=(np.linalg.norm(final[y,x]-ref,axis=1)<35.)[distinct].mean()
        stays=(np.linalg.norm(final[yy,xx]-ref,axis=1)<35.)[distinct].mean()
        self.last.update(follows=float(follows), stays=float(stays))
        if follows*distinct.sum()>=12 and follows>.20 and follows-stays>.15 and follows>2*stays:
            return "confirmed"
        if stays>.5 and follows<.25:
            return "contradicted"
        return "unknown"


def press_cycle_status(track, down_peak):
    """Only depression observed before withdrawal can support a released cycle."""
    if track is None or not track.valid or track.current is None or down_peak < 1.5:
        return "unknown"
    return "confirmed" if abs(track.current) < max(1., .3 * down_peak) else "contradicted"


def start_surface(primitives, point, kind):
    obs = tools._obs(primitives)
    image = obs["vision"]["cam_head"]["color"]
    r, c, depth = sight.head_view().project(point)
    r, c = int(round(float(r))), int(round(float(c)))
    if depth <= 0 or not (0 <= r < image.shape[0] and 0 <= c < image.shape[1]):
        return None
    seg = primitives.sam3_client.segment(image, point=[r,c], min_score=.2)
    if not seg.found:
        return None
    mask = np.asarray(seg.mask, bool)
    if mask.shape != image.shape[:2] or not mask[r,c]:
        return None
    robot = sight.robot_pixels(sight.head_view(), tools._shown(obs), own=None, scale=1., between=False)
    return SurfaceTrack(image, mask, point, kind, robot)
