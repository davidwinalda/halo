"""Keep the deployed Tutur Studio GPU awake (for a demo or a recording) or let it sleep again, without a redeploy.

  python studio/awake.py on     # one L4 stays up: no wake-up wait, about $0.80 an hour until switched off
  python studio/awake.py off    # back to sleeping 20 minutes after the last request
"""
import sys

import modal

studio = modal.Cls.from_name("tutur-studio", "Studio")()
if sys.argv[1:] == ["on"]:
    studio.update_autoscaler(min_containers=1)
elif sys.argv[1:] == ["off"]:
    studio.update_autoscaler(min_containers=0)
else:
    sys.exit(__doc__)
print(f"Tutur Studio awake mode: {sys.argv[1]}")
