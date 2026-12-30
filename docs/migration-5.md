# Upgrading from 4.x to 5.0

`v5.0.0` trims accumulated API surface and removes overdue 3.x deprecation shims:

1. **Grouped retry kwargs into `Retries(...)`:**
   - Simple integer retries are unchanged (`retries=2`).
   - Replace flat kwargs (`retry_delay`, `retry_backoff`, `retry_on`, `retry_memory_multiplier`, `max_memory`, `retry_timeout_multiplier`) on `@app.function`, `with_options`, `.remote()`, `.spawn()`, `.map()`, and `.starmap()` with `retries=Retries(max_retries=..., delay=..., backoff=..., on=..., memory_multiplier=..., max_memory=..., timeout_multiplier=...)`.
2. **Removed legacy `num_gpus` alias:** use `min_gpus=` everywhere (`@app.function`, `with_options`, `Function.min_gpus`).
3. **Removed 3.x shims scheduled for 4.0:**
   - `App._entrypoint` → `App.entrypoint`
   - `App._repo_root` → `App.repo_root`
   - `runplz.backends._ssh_common` → `runplz.backends.ssh_common`
   - `runplz.backends.brev.<moved_ssh_common_name>` → import directly from `runplz.backends.ssh_common`
4. **Trimmed `runplz.storage.__all__` (130 → 22 symbols):** `dir(runplz.storage)` now lists only the 4 core verbs (`ref`, `volume`, `output`, `profile`), profile registry helpers, core descriptors/receipts, and typed errors. Provider/plumbing symbols remain in their submodules (`runplz.storage.object_store`, `runplz.storage.volumes`, etc.) and resolve lazily on `runplz.storage` for compatibility.
