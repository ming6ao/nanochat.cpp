# syntax=docker/dockerfile:1

# The device-build image: one pinned CUDA toolchain, outside the checkout.
#
# This file states the userspace and nothing else. Which toolkit, which
# compiler, and which files go in are the pins: the build runs the same
# installer a host runs, so a version appears in exactly one place
# (`tools/bootstrap/toolchain.toml`) and the digest table stays the only
# statement of what may be downloaded.
#
# Build it through the entry point, which computes the tag from those pins:
#
#   tools/nanochat image build
#
# A tag from this file alone would answer for whichever pins happened to be
# checked out at build time and for no other. See README.md.
#
# The base is pinned by digest, and it moves in one commit with the pins.
# `ubuntu:24.04` is a rolling tag: a rebuilt base carries a newer C library than
# the one `packages.lock.toml` recorded, and the pinned compiler set then
# contradicts it. Refresh both together -- `python3 tools/bootstrap/bootstrap.py
# pin`, then the digest below -- and rebuild. README.md states the command that
# reads a digest, and the two failures that mean this pair drifted.

FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b

# The installer's own prerequisites, and the only packages this file names:
# `bootstrap.py` is standard-library Python that drives `apt-get`, `dpkg-deb`,
# and https archives. Nothing here is a tree pin.
#
# `binutils` is here for two readers: Bazel's autoconfiguration asks for `ar`
# beside `CC` and fails without it, and the symbol gate runs `nm` and `readelf`.
# The unpacked compiler set carries its own copies, but their libraries are not
# on the loader path, so a bare image gets the release's own tools instead.
RUN apt-get update \
 && apt-get install --yes --no-install-recommends ca-certificates python3 \
      binutils \
 && rm -rf /var/lib/apt/lists/*

# The installer, and only the installer. The checkout is mounted at run time and
# never copied, so an image cannot go stale against a tree.
COPY tools/bootstrap/ /opt/nanochat-src/tools/bootstrap/

# The toolchain, in the directory a host writes into its checkout: the compiler
# set, the CUDA toolkit, bazelisk, and clang-format, unpacked with no maintainer
# script and no package-manager registration.
ENV NANOCHAT_LOCAL_DIR=/opt/nanochat

# The wrapper directory leads `PATH` before the install, so the installer finds
# the compiler it has just unpacked when it writes the host file.
ENV PATH=/opt/nanochat/toolchain/bin:$PATH
RUN python3 /opt/nanochat-src/tools/bootstrap/bootstrap.py install \
    --write-bazelrc

# That host file now states the toolkit path and the compiler, and `BAZELRC`
# names it. A host file that states a compiler keeps it: the entry point defers
# to one rather than probing, so the two lines are what a container without a
# plain `gcc` needs. The workspace `.bazelrc` is read first and still applies,
# so `--config=cuda` and the arch pin keep their meaning.
ENV BAZELRC=/opt/nanochat/bazelrc

# The Bazel home a run mounts, so its cache outlives the container.
RUN mkdir -p /opt/nanochat/home

CMD ["/bin/bash"]
