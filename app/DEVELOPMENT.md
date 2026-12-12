# Development and verification

## Backend tests

From the `app` directory, install the runtime dependencies for your platform and run the tests. The desktop dependency set uses SQLite and ONNX Runtime. The Docker dependency set also uses PyTorch, PostgreSQL, Redis and Celery.

```bash
python -m unittest discover -s backend/tests -v
```

The suite checks the API, segmentation post-processing, grain measurements, history persistence, sample assets, ECPN failures and image alignment.

## Sample endpoint

The default image and mask are packaged in `backend/samples`, so they are
available both locally and in the backend Docker image. The paths can be
overridden with `SAMPLE_IMAGE_PATH` and `SAMPLE_MASK_PATH`.

## ECPN runtime policy

- `ECPN_DEVICE`: `cpu`, `cuda`, or `cuda:N`; defaults to `cpu`.
- `ECPN_RUNTIME`: `auto`, `onnx`, or `torch`; the desktop build uses ONNX on CPU.
- ECPN is the only segmentation engine. An inference failure returns HTTP 503
  with a clear user-facing message and separate technical details.
- `/health` reports sample readiness, model readiness, device, runtime, and the
  last model error.

## Frontend API routing

Vite dev mode and the Docker build use `/api`. Vite proxies requests to
`http://127.0.0.1:8000`, and nginx proxies them to the Compose service `backend`.
The standalone build and a plain `npm run build` served by FastAPI send requests
to the origin root. Set `VITE_API_URL` during the build for another origin or proxy.

```bash
cd frontend
npm ci
npm test
npm run build
```

## ECPN weights

Run `git lfs pull` from the repository root to obtain the PyTorch checkpoints and ONNX exports. Keep `MLEEP-single.onnx` and `MLEEP-single.onnx.data` in the same directory. The [ECPN project](https://github.com/jiazhou-garland/ECPN) provides the original model and checkpoint references.
