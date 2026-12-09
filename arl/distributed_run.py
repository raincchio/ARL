"""Network-hardened wrapper around ``torch.distributed.run`` (``torchrun``).

Containerized multi-node environments frequently share an unresolvable hostname
(e.g. ``asllm-xing`` absent from ``/etc/hosts`` and DNS). ``torchrun`` calls
``socket.getfqdn()`` once per worker when recording lifecycle events, causing a
100-200+ second hang on shutdown. Calling :func:`arl.netenv.harden_network_env`
before delegating to ``torch.distributed.run.main`` pins the local hostname to
its outbound IP so shutdown completes in milliseconds.
"""

from __future__ import annotations

import sys

from arl.netenv import harden_network_env


def main() -> None:
    harden_network_env()
    from torch.distributed.run import main as torchrun_main

    sys.exit(torchrun_main())


if __name__ == "__main__":
    main()
