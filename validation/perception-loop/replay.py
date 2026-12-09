"""Compatibility entry for the maintained generic DINOv2 replay.

Historical CI comparison results remain under results/. The runtime no longer
contains that filter; use --dataset, --assets and --out for current validation.
"""
from replay_generic import main

if __name__ == '__main__':
    main()
