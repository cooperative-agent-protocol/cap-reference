# Copyright 2026 CAP Authors
# SPDX-License-Identifier: Apache-2.0
"""The authority kernel's messages on the wire (RFC-0004): `node.Out` to `AuthorityFrame` and back.

Nothing is decided here. A frame that cannot be read as a message of this site - another configuration, an
addressee that is not on the roster, a body this version does not know, a number out of range - is `None`: for the
kernel a message that was lost, which can only stop a machine.

On the wire a machine is its id and the arbiter the empty id; in the kernel a machine is its index on the roster.
A gate's request, clock probe and "I have lost what I kept" do not name their machine: the arbiter takes the sender
from the connection the frame came in on (`decode(..., sender=...)`), never from the frame.
"""
from __future__ import annotations

from typing import Any

from cap.v0.core import authority_pb2 as pb

from cap_sdk.authority import kernel
from cap_sdk.authority.node import ARB, Bound, Lost, Out, Probe, Refused, Renewed, Reply, Request, Setup


def _numbers(d: dict) -> list:
    return [pb.AuthorityCellNumber(cell=c, number=n) for c, n in sorted(d.items())]


def _gid(gid: tuple) -> pb.AuthorityGrantId:
    return pb.AuthorityGrantId(epoch=gid[0], number=gid[1])


def encode(setup: Setup, out: Out) -> pb.AuthorityFrame:
    """The frame that carries `out`. Raises ValueError for what is not a message of the kernel."""
    m = out.msg
    frame = pb.AuthorityFrame(config=setup.fingerprint(), timeline=out.line, to_id=setup.name(out.to))
    if isinstance(m, kernel.Grant):
        frame.grant.CopyFrom(pb.AuthorityGrant(id=_gid(m.gid), expiry_ms=m.expiry, seen=_numbers(m.seen)))
    elif isinstance(m, Refused):
        frame.refusal.CopyFrom(pb.AuthorityRefusal(request=m.number, why=m.why, blockers=[
            pb.AuthorityBlockers(cell=c, machine_ids=[setup.name(a) for a in who])
            for c, who in sorted(m.blockers.items())]))
    elif isinstance(m, Bound):
        frame.bound.CopyFrom(pb.AuthorityBound(epoch=m.epoch, cells=list(m.cells)))
    elif isinstance(m, kernel.RegisterCall):
        frame.register_call.CopyFrom(pb.AuthorityRegisterCall(epoch=m.epoch))
    elif isinstance(m, Renewed):
        frame.renewed.CopyFrom(pb.AuthorityRenewed(nonce=m.nonce, epoch=m.epoch))
    elif isinstance(m, Reply):
        frame.clock_reply.CopyFrom(pb.AuthorityClockReply(probe=m.number, sent_ms=m.sent, received_ms=m.received,
                                                          replied_ms=m.replied))
    elif isinstance(m, Request):
        frame.request.CopyFrom(pb.AuthorityRequest(request=m.number, cells=list(m.cells), ahead=list(m.ahead),
                                                   life_ms=m.life, epoch=m.epoch, said=_numbers(m.said)))
    elif isinstance(m, kernel.Attest):
        frame.attestation.CopyFrom(pb.AuthorityAttestation(machine_id=setup.name(m.machine), epoch=m.epoch,
                                                           said=_numbers(m.said)))
    elif isinstance(m, kernel.Witness):
        frame.witness.CopyFrom(pb.AuthorityWitness(machine_id=setup.name(m.machine), cells=list(m.cells),
                                                   since_ms=m.since))
    elif isinstance(m, kernel.Register):
        frame.register.CopyFrom(pb.AuthorityRegister(machine_id=setup.name(m.machine), epoch=m.epoch,
                                                     cells=list(m.cells)))
    elif isinstance(m, Lost):
        frame.lost.CopyFrom(pb.AuthorityLost(machine_id=setup.name(m.machine), nonce=m.nonce))
    elif isinstance(m, Probe):
        frame.clock_probe.CopyFrom(pb.AuthorityClockProbe(probe=m.number, sent_ms=m.sent))
    else:
        raise ValueError(f"not a message of the authority kernel: {type(m).__name__}")
    return frame


class _Unread(Exception):
    pass


def decode(setup: Setup, frame: pb.AuthorityFrame, sender: str | None = None) -> Out | None:
    """What `frame` says, addressed as the kernel addresses (`Out.to`: the arbiter or a machine's index), or None
    when it is not a message of this site. `sender`: the id of the machine whose connection the frame came in on
    (the arbiter's side gives it; a gate's side leaves it None)."""
    if frame.config != setup.fingerprint():
        return None
    size = setup.grid.size

    def machine(name: str) -> int:
        index = setup.index(name)
        if index is None:
            raise _Unread
        return index

    def cell(c: int) -> int:
        if not 0 <= c < size:
            raise _Unread
        return c

    def numbers(pairs: Any) -> dict:
        return {cell(p.cell): int(p.number) for p in pairs}

    def gid(g: pb.AuthorityGrantId) -> tuple:
        return (int(g.epoch), int(g.number))

    try:
        to = ARB if frame.to_id == "" else machine(frame.to_id)
        me = None if sender is None else machine(sender)
        body = frame.WhichOneof("body")
        b = getattr(frame, body) if body else None
        if body == "grant":
            msg: Any = kernel.Grant(to, gid(b.id), int(b.expiry_ms), numbers(b.seen))
        elif body == "refusal":
            msg = Refused(to, int(b.request), b.why,
                          {cell(x.cell): tuple(machine(a) for a in x.machine_ids) for x in b.blockers})
        elif body == "bound":
            msg = Bound(to, int(b.epoch), tuple(cell(c) for c in b.cells))
        elif body == "register_call":
            msg = kernel.RegisterCall(to, int(b.epoch))
        elif body == "renewed":
            msg = Renewed(to, int(b.nonce), int(b.epoch))
        elif body == "clock_reply":
            msg = Reply(to, int(b.probe), int(b.sent_ms), int(b.received_ms), int(b.replied_ms))
        elif body == "attestation":
            msg = kernel.Attest(to, machine(b.machine_id), int(b.epoch), numbers(b.said))
        elif body == "witness":
            msg = kernel.Witness(to, machine(b.machine_id), tuple(cell(c) for c in b.cells), int(b.since_ms))
        elif body == "register":
            msg = kernel.Register(to, machine(b.machine_id), int(b.epoch), tuple(cell(c) for c in b.cells))
        elif body in ("request", "clock_probe", "lost"):         # a gate's own: its machine is the connection's
            if me is None or to != ARB:
                raise _Unread
            if body == "request":
                msg = Request(me, int(b.request), tuple(cell(c) for c in b.cells), int(b.life_ms),
                              tuple(cell(c) for c in b.ahead), ARB, int(b.epoch), numbers(b.said))
            elif body == "clock_probe":
                msg = Probe(me, int(b.probe), int(b.sent_ms))
            else:
                if b.machine_id != sender:
                    raise _Unread
                msg = Lost(me, int(b.nonce))
        else:
            raise _Unread
    except _Unread:
        return None
    return Out(to, frame.timeline, msg)


__all__ = ["decode", "encode"]
