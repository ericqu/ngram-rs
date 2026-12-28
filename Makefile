DIST_DIR ?= dist

# OS Specific command
ifeq ($(OS),Windows_NT)
	VENV_DIR := .venv
	VENV_BIN := .venv/Scripts
	RMRF := rm -rf
	MVF := move /Y
else
	VENV_DIR := .venv
	VENV_BIN := .venv/bin
	RMRF := rm -rf
	MVF := mv -f
endif

# uv and maturin use this environment, rather than another one that they would find.
export VIRTUAL_ENV := $(abspath $(VENV_DIR))

# Version of the packages, to publish only the files of this version.
VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml)

# Cross-compilation targets
MACOS_AA_TARGET := aarch64-apple-darwin
MACOS_X8_TARGET := x86_64-apple-darwin
LINUX_AA_TARGET := aarch64-unknown-linux-gnu
LINUX_X8_TARGET := x86_64-unknown-linux-gnu
WINDOWS_TARGET := x86_64-pc-windows-msvc

RUSTFLAGS_NATIVE := -C target-cpu=native -C opt-level=3
RUSTFLAGS_X86_64_V3 := -C target-cpu=x86-64-v3 -C opt-level=3
RUSTFLAGS_APPLE_M1 := -C target-cpu=apple-m1 -C opt-level=3

# Create a virtual environment
define create_venv
	$(RMRF) $(VENV_DIR)
	uv venv $(VENV_DIR)
	uv pip install --upgrade --compile-bytecode --no-build -r requirements-python.txt
endef

# Create a virtual environment for a specific platform
define create_venv_py
	$(RMRF) $(VENV_DIR)
	uv venv $(VENV_DIR) --python $(1)
	uv pip install --upgrade --compile-bytecode --no-build -r requirements-python.txt
endef

# Polars loads whichever library it finds in the package folder, so remove modules left
# by earlier builds (their file name differs between abi3 and per-version builds).
define clean_polars_module
	$(RMRF) ngram_polars/ngram_polars/*.so ngram_polars/ngram_polars/*.pyd
endef

.PHONY: ngram_rs_release
ngram_rs_release:	clippy
	cargo build --locked -p ngram_rs -r

.PHONY: ngram_polars_dev 
ngram_polars_dev: clippy
	$(call create_venv)
	$(call clean_polars_module)
	$(VENV_BIN)/maturin develop --locked -m ngram_polars/Cargo.toml --release

.PHONY: test
test: clippy ngram_polars_dev
	RUSTFLAGS="$(RUSTFLAGS_NATIVE)" cargo test --locked -p ngram_rs
	$(VENV_BIN)/pytest ngram_polars/tests

# Speed of the core library (ngram_rs/benches).
.PHONY: bench
bench:
	RUSTFLAGS="$(RUSTFLAGS_NATIVE)" cargo bench --locked -p ngram_rs --bench speed_bench

# One abi3 wheel per platform, valid for every Python >= 3.10 (see the pyo3 features in
# ngram_polars/Cargo.toml), so polars is compiled once per platform.
POLARS_ABI3_PYTHON := 3.10
# Through `uv run`, which activates the venv: --zig needs the ziglang package installed
# there, and calling $(VENV_BIN)/maturin directly does not find it.
POLARS_WHEEL = $(VENV_BIN)/uv run --python $(POLARS_ABI3_PYTHON) python -m maturin build --locked -m ngram_polars/Cargo.toml --release --strip --out $(DIST_DIR)

.PHONY: ngram_polars_release
ngram_polars_release: test ngram_polars_wheels

# The wheels alone, without the tests that `ngram_polars_release` runs first.
.PHONY: ngram_polars_wheels
ngram_polars_wheels:
	$(call clean_polars_module)
	$(call create_venv_py, $(POLARS_ABI3_PYTHON))
	$(VENV_BIN)/maturin sdist -m ngram_polars/Cargo.toml --out $(DIST_DIR)
	RUSTFLAGS="$(RUSTFLAGS_APPLE_M1)" $(POLARS_WHEEL) --target $(MACOS_AA_TARGET)
	RUSTFLAGS="$(RUSTFLAGS_X86_64_V3)" $(POLARS_WHEEL) --target $(MACOS_X8_TARGET)
	RUSTFLAGS="$(RUSTFLAGS_X86_64_V3)" $(POLARS_WHEEL) -i python$(POLARS_ABI3_PYTHON) --target $(LINUX_X8_TARGET) --manylinux 2014 --zig
	$(POLARS_WHEEL) -i python$(POLARS_ABI3_PYTHON) --target $(LINUX_AA_TARGET) --manylinux 2014 --zig
	RUSTFLAGS="$(RUSTFLAGS_X86_64_V3)" $(POLARS_WHEEL) -i python$(POLARS_ABI3_PYTHON) --target $(WINDOWS_TARGET)

# Runs the plugin tests with the oldest supported Python polars (see pyproject.toml) and the
# latest patch of every later minor release, each in a throw-away uv environment. The
# versions that pass are written into ngram_polars/README.md between the polars-compat
# markers; failures are only printed, and make exits 1.
#   make polars_compat POLARS_VERSIONS="1.25.0 2.2.0"   # explicit list
#   make polars_compat POLARS_PRE=1                     # also the newest pre-release
COMPAT_DIR := $(DIST_DIR)/polars_compat
POLARS_VERSIONS ?=
POLARS_PRE ?=

.PHONY: polars_compat
polars_compat:
	$(call create_venv)
	$(RMRF) $(COMPAT_DIR)
	$(VENV_BIN)/maturin build --locked -m ngram_polars/Cargo.toml --release --out $(COMPAT_DIR)
	$(VENV_BIN)/python ngram_polars/scripts/polars_compat.py --wheel-dir $(COMPAT_DIR) \
		--readme ngram_polars/README.md \
		$(if $(POLARS_VERSIONS),--versions $(POLARS_VERSIONS)) $(if $(POLARS_PRE),--pre)

# Rust and Python suites merged into target/llvm-cov/html (needs a recent cargo-llvm-cov,
# 0.9 or later). Everything is built and installed under $(COV_DIR), so that no
# instrumented module ends up in $(VENV_DIR) or in the package folder.
COV_DIR := $(CURDIR)/target/coverage
COV_BIN := $(COV_DIR)/venv/$(notdir $(VENV_BIN))

.PHONY: coverage
coverage: export VIRTUAL_ENV := $(COV_DIR)/venv
coverage:
	uv venv --allow-existing $(COV_DIR)/venv
	uv pip install --no-build -r requirements-python.txt
	set -e; export CARGO_TARGET_DIR="$(COV_DIR)/target"; eval "$$(cargo llvm-cov show-env --sh)"; \
	cargo llvm-cov clean --workspace; \
	cargo test --locked -p ngram_rs; \
	$(COV_BIN)/maturin build --locked -m ngram_polars/Cargo.toml --out $(COV_DIR)/whl; \
	uv pip install --reinstall --no-deps $(COV_DIR)/whl/ngram_polars-$(VERSION)-*.whl; \
	PYTHONSAFEPATH=1 $(COV_BIN)/python -m pytest ngram_polars/tests; \
	cargo llvm-cov report --html --output-dir target/llvm-cov; \
	cargo llvm-cov report --summary-only --show-missing-lines

.PHONY: licences
licences:
	cargo about generate about.hbs -o THIRD_PARTY_LICENCES.html

.PHONY: publish_ngram_rs
publish_ngram_rs: test licences
	cargo doc --locked -p ngram_rs --no-deps
	cargo publish --locked -p ngram_rs

# only manual when local dist is filled with the artifacts
.PHONY: publishing_pypi
publishing_pypi:
	$(VENV_BIN)/python -m twine upload $(DIST_DIR)/ngram_polars-$(VERSION)[-.]* --verbose

# only manual when local dist is filled with the artifacts
.PHONY: publishing_testpypi
publishing_testpypi:
	$(VENV_BIN)/python -m twine upload --repository-url https://test.pypi.org/legacy/ $(DIST_DIR)/ngram_polars-$(VERSION)[-.]* --verbose

.PHONY: clean
clean:
	rustup update
	rustup component add llvm-tools-preview
	cargo clean
	$(RMRF) .pytest_cache
	$(RMRF) .venv
	$(RMRF) target
	$(RMRF) $(DIST_DIR)

# The only target that changes dependency versions: run it on purpose, then test and
# commit Cargo.lock.
.PHONY: update_deps
update_deps:
	cargo update

# After changing `version` in Cargo.toml: copies it to Cargo.lock, without updating any
# dependency. Changes nothing when it is up to date.
.PHONY: update_version
update_version:
	@cargo metadata --locked --format-version 1 > /dev/null 2>&1 || cargo update --workspace

.PHONY: clippy
clippy: update_version
	cargo fmt --all
	cargo clippy --locked -p ngram_rs --all-targets -- -D warnings
	cargo clippy --locked -p ngram_polars -- -D warnings
