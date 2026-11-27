# Security

mesh runs code and accepts files from machines you may not control. Treat it
accordingly.

## Reporting

Email **manish.tiwari.09@zohomail.in** rather than opening a public issue. You
will get a reply within a few days. Please include the version, the platform
and a reproduction if you have one.

## What is in scope

- Code execution through crafted payloads sent to the coordinator
  (`/api/v1/nodes`, `/api/v1/heartbeat`) or through a malicious worker.
- Path traversal or arbitrary write in the registry or dashboard host.
- Denial of service that survives the round timeout.
- Anything that leaks the location fields of a user who did not consent.

## Known weaknesses — please read before deploying

These are design limitations, not bugs, and they are listed so nobody deploys
this and assumes otherwise:

1. **The coordinator trusts its clients.** Any peer that can reach the port can
   register, claim any hardware profile it likes, and send any update. There is
   no signed identity yet.
2. **Authentication is a shared secret in a header** (`X-Mesh-Token`). It
   authenticates a client, not a machine, and it is not encryption. Put this
   behind TLS or a private network.
3. **Deserialisation.** Payloads are loaded with `weights_only=True` precisely
   because they arrive from strangers. Do not relax that.
4. **Verification is a gate, not a proof.** The norm and consensus-direction
   checks stop naive poisoning. A patient adversary who stays aligned with the
   consensus will get through.
5. **The agent reports what it can see.** A machine can overstate its VRAM.

Do not run the coordinator on the open internet without TLS, a token, and a
network policy that limits who can reach it.
