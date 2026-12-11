# Security and safe deployment

This project is an experimental, supervised research rover, not a certified mobility aid. Do not deploy autonomously or around people without independent hardware validation. Always use a dry run, validated speed limits, an operator-held deadman, joystick priority, and an independent physical stop.

## Network boundary

The telemetry protocol is plain TCP/JSONL and can accept instruction changes; it is not an authentication or encryption layer. Both wrappers and the dashboard CLI default to loopback. Do not forward their ports to the internet or bind them to a shared network without an independent trusted security boundary.

On the rover, start the normal dry-run wrapper with telemetry enabled. On the laptop, establish authenticated SSH forwarding in a separate terminal:

```bash
ssh -N -L 8765:127.0.0.1:8765 user@jetson
bin/dashboard.sh 127.0.0.1
```

The second command runs in another terminal. Visit http://127.0.0.1:8050. Verify the SSH host key and use your own authorized account. Binding to a non-loopback interface is an explicit operator choice, not a secure transport by itself.

## Checkpoints

Inference weights use Safetensors. New optimizer checkpoints use restricted PyTorch loading and a primitive NumPy RNG representation. Older training states may contain pickled NumPy objects. Only for a trusted checkpoint that you created yourself, set ROVER_TRUST_LEGACY_CHECKPOINT=1 for that resume operation. Never set it for untrusted downloads. Test resumption before relying on it. Keep raw training state private; distribute only reviewed inference artifacts.

## Reporting

Report suspected security or privacy issues privately to the repository owner rather than posting secrets, private paths or camera recordings in public issues. Rotate any exposed credential before attempting history cleanup.

## Publication gate

Do not change repository visibility until all reachable Git history, commit and tag identities, Git LFS objects, release artifacts and third-party licensing/ownership have been reviewed. A clean new repository populated only with approved rewritten branches is preferable to exposing old pull-request refs. See docs/public_release.md.
