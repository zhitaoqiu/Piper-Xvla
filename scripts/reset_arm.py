#!/usr/bin/env python3
"""Quick arm reset — move to a safe home position and open gripper."""

import _bootstrap  # noqa: F401

import argparse
import time
import numpy as np
from piper_smolvla.hardware import OfficialPiperSdkBackend, PiperHardwareConfig

# Safe home: J1~0, J2~0, J3~0, J4~0, J5~0.33, J6~0, gripper_open
HOME = (0.0, 0.0, 0.0, 0.0, 0.33, 0.02, 0.0995)

STEP_RAD = 0.05
TOLERANCE = 0.01
VELOCITY = 25


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--can-port", default="can0")
    p.add_argument("--target", type=float, nargs=7, default=HOME,
                   help="Target joint positions (J1-J6 + gripper)")
    args = p.parse_args()
    target = tuple(args.target)

    backend = OfficialPiperSdkBackend(PiperHardwareConfig(
        can_port=args.can_port, enable_on_connect=False,
        disable_on_disconnect=False, call_master_slave_config=False,
        velocity_pct=VELOCITY,
    ))

    try:
        backend.connect()
        print(f"connected: {args.can_port}")

        state = backend.read_state()
        print(f"current: {[round(v, 4) for v in state]}")

        for step in range(500):
            current = np.asarray(backend.read_state(), dtype=np.float32)
            diff = np.asarray(target[:6]) - current[:6]
            if np.abs(diff).max() < TOLERANCE:
                print(f"reached target (step {step})")
                break

            step_vec = np.clip(diff, -STEP_RAD, STEP_RAD)
            action = np.zeros(7, dtype=np.float32)
            action[:6] = current[:6] + step_vec
            action[6] = target[6]
            backend.write_action(action)
            time.sleep(0.05)

        final = backend.read_state()
        print(f"final:   {[round(v, 4) for v in final]}")

    finally:
        backend.disconnect()
        print("disconnected")


if __name__ == "__main__":
    main()
