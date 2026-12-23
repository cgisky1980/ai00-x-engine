# NOTICE — Ai00-X Engine

`ai00-engine` (crate `ai00_engine`) is a modified derivative of **RustingStrata v1.8.8** by
**Vasyl Trefilov** (https://github.com/RustingStudio/RustingStrata).

> Uses RustingStrata by Vasyl Trefilov.

It is distributed under the **RustingStrata License 1.0** — see [LICENSE.md](LICENSE.md).
The original copyright notice and license are kept verbatim.

## Modifications made by the Ai00-X project

1. Renamed the crate/binary to `ai00-engine` (`ai00_engine` library crate), extracted from the
   Ai00-X client workspace into the standalone repository `engines/ai00-engine` (published at
   https://github.com/cgisky1980/ai00-engine). The desktop client references it as a sibling
   workspace repository and builds/reuses its `ai00-engine` binary.
2. Runtime data/cache directories renamed to `ai00_engine` so they do not collide with an
   installed upstream RustingStrata.
3. Disabled the upstream self-updater: `update::notice()` no longer contacts GitHub at startup and
   `update` refuses to replace the binary (`src/update.rs`). `ai00-engine` is shipped and updated
   with the Ai00-X desktop client.
4. Ai00-X specific engine work (RWKV-7 support and K-quant int8 tensor-core batched decode, model
   families, server endpoints, integration hooks) is documented in the Ai00-X workspace `参考/`
   records.
5. Upgraded the built-in web chat page into the Ai00-X Engine management/test console (model
   status, health/endpoint checks, chat throughput test, RWKV CLI test entry points) and added the
   `GET /api/engine` introspection endpoint.
