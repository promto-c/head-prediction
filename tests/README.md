# Qualification

Run `npm run build && npm test && npm run test:package` without a model or GPU.
The tests exercise API contracts, pack/import/typecheck, read-ahead, resource
ownership, pipeline reuse and capability gates.

The other scripts retain GNM Studio's kernel/model hardware qualification
fixtures. They are not packaged or run by the unit command. They need a
matching local GNM v4 packed model release, the original checkpoint-conversion
fixtures and Chrome. Set `GNM_STUDIO_ROOT` when the Studio checkout is not a
sibling directory. Use the local model asset server for tests referring to
`http://127.0.0.1:7865/`; no public service is required. Example commands:

```sh
GNM_HEADED=1 GNM_TEST_SOFTWARE=0 GNM_POLICY=profile GNM_MATRIX=1 \
  GNM_MATRIX_ATTENTION=1 GNM_FUSION_TILE=64 node tests/glr-native-full.mjs
GNM_HEADED=1 \
  GMR_REPORT=/tmp/gmr-native.json node tests/gmr-native-browser.mjs
```

These optional tests qualify the supported GLR and GMR precision policies.
Historical experimental results remain in the GNM Studio benchmark records.
Use `GNM_MODEL_ROOT` or `GMR_NATIVE_ASSETS` for an isolated checkpoint candidate. The built Studio GLR-worker and full reconstruction
UI tests stay in GNM Studio.
