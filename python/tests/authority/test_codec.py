# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""The authority kernel's messages on the wire: every kind comes back as it was written, and nothing that is not a
message of this site is read as one."""
from __future__ import annotations

import pytest

pb = pytest.importorskip("cap.v0.core.authority_pb2")

from cap_sdk.authority import codec, kernel  # noqa: E402
from cap_sdk.authority.cells import Grid  # noqa: E402
from cap_sdk.authority.node import (  # noqa: E402
    ARB,
    Bound,
    Lost,
    Out,
    Probe,
    Refused,
    Renewed,
    Reply,
    Request,
    Setup,
)

SETUP = Setup(("loader", "carrier", "dozer"), Grid(-10.0, 5.0, 1.0, 8, 6), kernel.Config(100, 3000, 20000, 5000))
A, B, C = (SETUP.index(n) for n in ("loader", "carrier", "dozer"))
LINE = "boot-1234#2"

FROM_THE_ARBITER = [
    kernel.Grant(A, (7, 41), 123456789012, {3: 0, 4: 2}),
    Refused(B, 17, "bound to another machine", {3: (A,), 4: (A, C), 5: ()}),
    Bound(C, 7, (0, 3, 47)),
    kernel.RegisterCall(C, 8),
    Renewed(A, (1 << 61) + 5, 9),
    Reply(A, 5, -7, 1 << 40, (1 << 40) + 3),
]
FROM_A_GATE = [
    Request(A, 18, (3, 4, 5), 20000, (6, 7, 2), ARB, 7, {3: 2}),
    Request(A, 19, (0,), 1),
    kernel.Attest(ARB, A, 7, {3: 3, 4: 1}),
    kernel.Witness(ARB, B, (3, 4), 123456789012),
    kernel.Register(ARB, A, 8, (3, 4)),
    Lost(A, (1 << 61) + 5),
    Probe(A, 6, 123),
]


def over_the_wire(out: Out, sender: str | None, setup: Setup = SETUP) -> Out | None:
    data = codec.encode(SETUP, out).SerializeToString()
    return codec.decode(setup, pb.AuthorityFrame.FromString(data), sender=sender)


@pytest.mark.parametrize("msg", FROM_THE_ARBITER, ids=lambda m: type(m).__name__)
def test_what_a_gate_is_sent_comes_back_as_written(msg):
    out = Out(msg.to, LINE, msg)
    assert over_the_wire(out, None) == out


@pytest.mark.parametrize("msg", FROM_A_GATE, ids=lambda m: type(m).__name__)
def test_what_a_gate_says_comes_back_as_written(msg):
    out = Out(ARB, "", msg)
    assert over_the_wire(out, "loader") == out


def test_the_way_ahead_keeps_its_order():
    ahead = over_the_wire(Out(ARB, "", FROM_A_GATE[0]), "loader").msg.ahead
    assert ahead == (6, 7, 2)                                        # nearest first: the arbiter grants in this order


def test_a_gate_speaks_for_the_machine_of_its_connection_only():
    request = Out(ARB, "", FROM_A_GATE[0])
    assert over_the_wire(request, None) is None                      # no connection: nobody's request
    assert over_the_wire(request, "carrier").msg.machine == B        # the connection's machine, whatever was meant
    assert over_the_wire(request, "a stranger") is None
    assert over_the_wire(Out(ARB, "", Lost(A, 5)), "carrier") is None   # names another machine than its connection
    assert over_the_wire(Out(B, "", FROM_A_GATE[0]), "loader") is None  # a request is for the arbiter


def test_what_is_not_of_this_site_is_not_read():
    grant = Out(A, LINE, FROM_THE_ARBITER[0])
    other = Setup(SETUP.machines, Grid(-10.0, 5.0, 1.0, 8, 7), SETUP.cfg)
    assert over_the_wire(grant, None, other) is None                 # another configuration
    frame = codec.encode(SETUP, grant)
    frame.to_id = "nobody"
    assert codec.decode(SETUP, frame) is None
    frame = codec.encode(SETUP, grant)
    frame.grant.seen.add(cell=SETUP.grid.size, number=1)
    assert codec.decode(SETUP, frame) is None                        # a cell that is none of the site's
    frame = codec.encode(SETUP, Out(B, LINE, FROM_THE_ARBITER[1]))
    frame.refusal.blockers[0].machine_ids.append("nobody")
    assert codec.decode(SETUP, frame) is None                        # a machine that is not on the roster
    empty = pb.AuthorityFrame(config=SETUP.fingerprint(), timeline=LINE, to_id="loader")
    assert codec.decode(SETUP, empty) is None                        # no body, or one this version does not know


def test_what_is_no_message_of_the_kernel_is_not_written():
    with pytest.raises(ValueError):
        codec.encode(SETUP, Out(A, LINE, "stop"))
