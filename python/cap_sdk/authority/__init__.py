# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0

"""Authority for space: who may be where, decided so that losing any message, clock or process can only stop a
machine (RFC-0004).

``kernel`` is the protocol itself, in plain Python without I/O: an arbiter that binds cells to machines before any
authority leaves it, and a gate at each machine that acts on nothing but what it holds. The other modules of this
package put it on a wire and on a disk; none of them decides anything.
"""
