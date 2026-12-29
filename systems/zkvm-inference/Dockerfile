# zkvm-inference adapter (systems/README.md), built by the Dockerfile rules (STANDARD.md §11.1) from
# upstream's own set-up at the pin: scripts/m5-gpu-setup.sh (Rust 1.99.0, protoc, SP1's GPU server)
# and scripts/m20-gpu.sh (crates/tensor-host with the features card,cuda). README.md §5 has the
# toolchain. B1 every FROM by digest; B2 one `fetch` stage, every download in inputs.lock or in
# upstream's Cargo.lock files; B3 `RUN --network=none` after it; B4 no patch or sed over upstream
# source; B5 /opt/iproofs/inputs.json; B6 the adapter commit and dirty flag as build arguments.
#
# Build with the systems/ directory as context (no GPU is needed to build):
#   docker build --build-arg IPROOFS_ADAPTER_COMMIT=$(git rev-parse HEAD) \
#     --build-arg IPROOFS_ADAPTER_DIRTY=$(test -z "$(git status --porcelain)" && echo false || echo true) \
#     -f systems/zkvm-inference/Dockerfile systems
# nvidia/cuda:12.8.1-devel-ubuntu24.04 (index digest, read 2026-12-28): the CUDA that SP1's GPU server
# was built with, and the least upstream's scripts accept. The devel image has nvcc, which builds the
# card's passes, and libcudart.so.12, which `tensor` and the server load.
FROM docker.io/nvidia/cuda@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS fetch
ENV DEBIAN_FRONTEND=noninteractive
# strace is not upstream's: the runner traces each verify call's file opens (STANDARD.md §6.4)
RUN rm -f /etc/apt/sources.list.d/cuda*.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends build-essential ca-certificates clang git \
    libclang-dev libssl-dev pkg-config python3 strace unzip xz-utils \
 && rm -rf /var/lib/apt/lists/*
COPY zkvm-inference/inputs.lock /fetch/inputs.lock
ADD --keep-git-dir=true https://github.com/darshankabariya/zkvm-inference.git#cc176ff8f9d024508f1849c0fd0a8cddcad2a100 /opt/zkvm-inference
ADD --checksum=sha256:891c6366d7100feda0bca4c03ce63f3c9ac827cbebbc283e7433061d42c6a376 https://static.rust-lang.org/dist/rust-1.99.0-x86_64-unknown-linux-gnu.tar.xz /fetch/
ADD --checksum=sha256:4acc9acc76d5079515b46346a485974457b5a79893cfb01112423c89aeb5aa10 https://static.rust-lang.org/rustup/archive/1.29.0/x86_64-unknown-linux-gnu/rustup-init /fetch/
ADD --checksum=sha256:3074ee900792fa7bf06ab56bd14af83048016cac08abf2a2ae34aaa571a9c110 https://github.com/protocolbuffers/protobuf/releases/download/v29.4/protoc-29.4-linux-x86_64.zip /fetch/
ADD --checksum=sha256:20ee4b96fa6e5a2ce8a9da523ee42b75c698658ae1d4366e57b52bdd642f1bdb https://github.com/succinctlabs/sp1/releases/download/v6.10.0/sp1_gpu_server_v6.10.0_x86_64.tar.gz /fetch/
ADD --checksum=sha256:10394a834a0ab325b3736a74d0b7087274f2c6a66e2b38f96ecf3e9ecdf9e7b5 https://github.com/succinctlabs/sp1/releases/download/v6.10.0/cargo_prove_v6.10.0_linux_amd64.tar.gz /fetch/
ADD --checksum=sha256:23905647c8ba007bed72e9207ceada06d08023f4dca73c87a122acbe7468ce07 https://github.com/succinctlabs/rust/releases/download/succinct-1.96.0-64bit-v3/rust-toolchain-x86_64-unknown-linux-gnu.tar.gz /fetch/
ADD --checksum=sha256:704d819265e5d1064d932968e9ee85fff2103ccc78c05b878c06943ba27b8507 https://files.pythonhosted.org/packages/99/61/522b973ba38987b22a4a71beaed2ea6ac9fd4f687baaa2bc9a45100625e0/numpy-2.5.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl /fetch/
ADD --checksum=sha256:fd6f3f93c9a0a7cc2788ee63fb763353d4bd2e89b0751bc78fcf7dda00bea774 https://files.pythonhosted.org/packages/28/50/f203ff3a3ddfe19308efc83c5a3a29ed02bf786732ec35e68bf9162f3365/safetensors-0.8.0-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl /fetch/
ENV CARGO_HOME=/opt/cargo RUSTUP_HOME=/opt/rustup PROTOC=/opt/protoc/bin/protoc \
    PATH=/opt/cargo/bin:/opt/sp1/bin:$PATH
# Both toolchains are linked into rustup under the names SP1's build asks for; the converter's Python
# environment is made where upstream's scripts make it, with the two packages it imports.
# The two SP1 crates fetched by name build a helper program with a cargo call of their own, from the
# Cargo.lock each ships.
RUN cd /opt/zkvm-inference && test "$(git rev-parse HEAD)" = cc176ff8f9d024508f1849c0fd0a8cddcad2a100 \
 && test "sha256:$(git archive --format=tar HEAD | sha256sum | cut -d' ' -f1)" \
         = "$(awk -F'\t' '$1 == "zkvm-inference" {print $3}' /fetch/inputs.lock)" \
 && tar -xJf /fetch/rust-1.99.0-x86_64-unknown-linux-gnu.tar.xz -C /tmp \
 && /tmp/rust-1.99.0-x86_64-unknown-linux-gnu/install.sh --prefix=/opt/rust \
    --components=rustc,cargo,rust-std-x86_64-unknown-linux-gnu \
 && mkdir -p /opt/succinct /opt/sp1/bin /opt/home/.sp1/bin \
 && tar -xzf /fetch/rust-toolchain-x86_64-unknown-linux-gnu.tar.gz -C /opt/succinct \
 && chmod -R a+rX /opt/succinct && chmod a+x /opt/succinct/bin/* \
 && chmod +x /fetch/rustup-init \
 && /fetch/rustup-init -y --no-modify-path --default-toolchain none \
 && rustup toolchain link stable-1.99.0 /opt/rust && rustup toolchain link succinct /opt/succinct \
 && rustup default stable-1.99.0 \
 && unzip -q /fetch/protoc-29.4-linux-x86_64.zip -d /opt/protoc && chmod -R a+rX /opt/protoc \
 && tar -xzf /fetch/cargo_prove_v6.10.0_linux_amd64.tar.gz -C /opt/sp1/bin \
 && tar -xzf /fetch/sp1_gpu_server_v6.10.0_x86_64.tar.gz -C /opt/home/.sp1/bin sp1-gpu-server \
 && chmod -R a+rX /opt/home && chmod a+x /opt/home/.sp1/bin/sp1-gpu-server /opt/sp1/bin/cargo-prove \
 && python3 -m venv --without-pip convert/.venv \
 && for w in /fetch/*.whl; do python3 -m zipfile -e "$w" convert/.venv/lib/python3.12/site-packages; done \
 && echo /opt/zkvm-inference/convert > convert/.venv/lib/python3.12/site-packages/intgpt2.pth \
 && convert/.venv/bin/python -I -c "import intgpt2.convert, safetensors.numpy" \
 && for c in tensor-host tensor-guest tensor-full-guest tensor-model-verifier; do \
      cargo fetch --locked --manifest-path crates/$c/Cargo.toml || exit 1; done \
 && for c in sp1-core-executor-runner sp1-core-executor-runner-binary; do \
      cargo fetch --locked --manifest-path /opt/cargo/registry/src/*/$c-6.10.0/Cargo.toml || exit 1; done \
 && rm -rf /tmp/rust-1.99.0-x86_64-unknown-linux-gnu \
    /fetch/*.tar.xz /fetch/*.tar.gz /fetch/*.whl /fetch/*.zip /fetch/rustup-init

FROM fetch
WORKDIR /opt/zkvm-inference
# `tensor` holds three guest programs. The one that every proof here is of, tensor-model-guest, is the
# file upstream tracks (programs/README.md), since the verifier accepts that program's proofs and no
# other's, and a rebuild need not give its bytes; the other two, of earlier milestones, are tracked
# nowhere and no command of the adapter reads them, so they are built. SP1_SKIP_PROGRAM_BUILD then has
# the build of `tensor` read all three as they lie, as scripts/m20-gpu.sh does.
# target-cpu: upstream builds on the proving machine with `native`, for the packed form of SP1's field;
# x86-64-v3 (AVX2) gives it too and runs on the machine that builds this image. sm_90 is the H200.
# The last lines hold the build to the recorded program and the verifier to no CUDA library.
RUN --network=none export CARGO_NET_OFFLINE=true \
 && scripts/place-programs.sh --check \
 && for g in tensor-guest tensor-full-guest; do (cd crates/$g && cargo prove build --locked) || exit 1; done \
 && elf=target/elf-compilation/riscv64im-succinct-zkvm-elf/release \
 && mkdir -p crates/tensor-model-guest/$elf \
 && cp programs/tensor-model-guest crates/tensor-model-guest/$elf/ \
 && SP1_SKIP_PROGRAM_BUILD=true CARD_ARCH=sm_90 RUSTFLAGS="-C target-cpu=x86-64-v3" \
    cargo build --release --locked --manifest-path crates/tensor-host/Cargo.toml --features card,cuda \
 && cargo build --release --locked --manifest-path crates/tensor-model-verifier/Cargo.toml \
 && cp crates/tensor-host/target/release/tensor \
       crates/tensor-model-verifier/target/release/tensor-model-verify /usr/local/bin/ \
 && tensor model-program | grep -q "vkey=$(sed -n 's/^vkey_bytes32 //p' crates/tensor-model-verifier/program.txt)" \
 && ! readelf -d /usr/local/bin/tensor-model-verify | grep -q -i cuda \
 && rm -rf crates/*/target
COPY fake/write_inputs.py /opt/iproofs/write_inputs.py
COPY zkvm-inference/entrypoint zkvm-inference/weight_change.py /opt/adapter/
# SP1's client starts the GPU server at $HOME/.sp1/bin, and downloads it where it is missing; the home
# of the user in /etc/passwd is what both `docker run` and the hosted harness give as HOME.
RUN --network=none useradd --uid 10001 --no-create-home --home-dir /opt/home adapter \
 && python3 /opt/iproofs/write_inputs.py /fetch/inputs.lock /opt/iproofs/inputs.json \
    rust="$(rustc --version)" cargo="$(cargo --version)" gcc="$(gcc -dumpfullversion)" \
    cuda="$(nvcc --version | grep -o 'V[0-9.]*$')" sp1="$(/opt/home/.sp1/bin/sp1-gpu-server --version)" \
    protoc="$($PROTOC --version)" strace="$(strace -V | head -1)"
ARG IPROOFS_ADAPTER_COMMIT=unknown
ARG IPROOFS_ADAPTER_DIRTY=true
ENV IPROOFS_ADAPTER_COMMIT=${IPROOFS_ADAPTER_COMMIT} IPROOFS_ADAPTER_DIRTY=${IPROOFS_ADAPTER_DIRTY}
USER 10001
ENTRYPOINT ["python3", "/opt/adapter/entrypoint"]
