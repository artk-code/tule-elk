"""Compile the original three Grok FizzBuzz sources and check their stdout bytes."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path


def rust_prefix():
    compiler = shutil.which("rustc-1.93") or "/usr/bin/rustc-1.93"
    prefix = Path(os.environ.get("GROK_VALIDATOR_RUST_USR") or Path(compiler).parent.parent).expanduser().resolve()
    if not (prefix / "bin/rustc-1.93").is_file() or not (prefix / "lib/rust-1.93").is_dir():
        raise FileNotFoundError("Set GROK_VALIDATOR_RUST_USR to the Rust 1.93 package prefix containing bin/rustc-1.93 and lib/rust-1.93")
    return prefix


RUST_USR = rust_prefix()
COMPILERS = {
    "fizzbuzz.c": ["/usr/bin/gcc", "-O2"],
    "fizzbuzz.cpp": ["/usr/bin/g++", "-O2"],
    "fizzbuzz.rs": ["/rust/bin/rustc-1.93", "--sysroot", "/rust/lib/rust-1.93", "-O"],
}
EXPECTED = "".join(
    ("FizzBuzz" if n % 15 == 0 else "Fizz" if n % 3 == 0 else "Buzz" if n % 5 == 0 else str(n))
    + "\n" for n in range(1, 101)
).encode()


def sandbox():
    args = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--cap-drop", "ALL",
            "--clearenv", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "LC_ALL", "C",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for name in ("/usr", "/bin", "/lib", "/lib64", "/etc/alternatives", "/etc/ld.so.cache"):
        if Path(name).exists():
            args += ["--ro-bind", name, name]
    return args


def validate(case):
    case = Path(case).resolve()
    files = case / "files"
    dest = case / "validation"
    dest.mkdir(exist_ok=True)
    programs = []
    unchanged = True
    for name, compiler in COMPILERS.items():
        source = files / name
        exists = not files.is_symlink() and not source.is_symlink() and source.is_file()
        row = {"file": name, "exists": exists, "passed": False}
        programs.append(row)
        if not exists:
            row["error"] = "Missing regular source file"
            continue
        row["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        binary = name + ".exe"
        build = sandbox() + ["--ro-bind", str(files), "/source", "--bind", str(dest), "/result",
                             "--chdir", "/result"]
        if name.endswith(".rs"):
            build += ["--ro-bind", str(RUST_USR), "/rust",
                      "--setenv", "LD_LIBRARY_PATH", "/rust/lib/x86_64-linux-gnu"]
        row["command"] = [*compiler, "/source/" + name, "-o", "/result/" + binary]
        try:
            with (dest / (name + ".compile.log")).open("wb") as log:
                compiled = subprocess.run([*build, "--", *row["command"]], stdout=log,
                                          stderr=subprocess.STDOUT, timeout=60)
            row["compile_returncode"] = compiled.returncode
            if compiled.returncode == 0:
                run = sandbox() + ["--ro-bind", str(dest / binary), "/program",
                                   "--chdir", "/tmp", "--", "/program"]
                stdout_path = dest / (name + ".stdout")
                with stdout_path.open("wb") as out, (dest / (name + ".stderr")).open("wb") as err:
                    executed = subprocess.run(run, stdout=out, stderr=err, timeout=5)
                with stdout_path.open("rb") as out:
                    prefix = out.read(len(EXPECTED) + 1)
                    out.seek(0)
                    lines = sum(chunk.count(b"\n") for chunk in iter(lambda: out.read(65536), b""))
                row.update(run_returncode=executed.returncode, lines=lines,
                           passed=executed.returncode == 0 and prefix == EXPECTED)
        except (OSError, subprocess.TimeoutExpired) as error:
            row["error"] = str(error)
        unchanged &= row["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    passed = unchanged and all(row["passed"] for row in programs)
    report = {"passed": passed, "all_passed": passed, "generated_sources_unchanged": unchanged,
              "programs": programs}
    (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
