"""Seal a file digest with DigiCert RFC 3161 and the two public OpenTimestamps pools."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

import requests

TSA = "http://timestamp.digicert.com"
CALENDARS = tuple(f"https://{host}.pool.opentimestamps.org" for host in "ab")
MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
HEADER = MAGIC + b"\x01\x08"  # Detached v1, SHA-256
PENDING = bytes.fromhex("83dfe30d2ef90c8e")
BITCOIN = bytes.fromhex("0588960d73d71901")


def openssl(*args, data=None):
    proc = subprocess.run(["openssl", *args], input=data, capture_output=True,
                          env={**os.environ, "LC_ALL": "C"}, timeout=30)
    if proc.returncode:
        raise ValueError("OpenSSL verification or encoding failed: " + proc.stderr.decode(errors="replace").strip())
    return proc.stdout


def parse_reply(text, digest):
    if not re.search(r"^Status: Granted\.$", text, re.M):
        raise ValueError("RFC 3161 status is not Granted")
    if not re.search(r"^Hash Algorithm: sha256$", text, re.M):
        raise ValueError("RFC 3161 imprint algorithm is not SHA-256")
    rows = re.findall(r"^    (0000|0010) - (.+)$", text, re.M)
    if [offset for offset, _ in rows] != ["0000", "0010"]:
        raise ValueError("Missing RFC 3161 imprint")
    imprint = b"".join(bytes.fromhex(line.split("  ", 1)[0].replace("-", " ")) for _, line in rows)
    if imprint != digest:
        raise ValueError("RFC 3161 imprint differs from file digest")
    stamp = re.search(r"^Time stamp: (\w{3} +\d+ \d\d:\d\d:\d\d)(\.\d+)? (\d{4}) GMT$", text, re.M)
    if not stamp:
        raise ValueError("Missing signed UTC time")
    # Preserve any signed fractional seconds beyond datetime's microsecond resolution.
    dt = datetime.strptime(stamp[1] + " " + stamp[3], "%b %d %H:%M:%S %Y")
    return dt.isoformat() + (stamp[2] or "") + "Z"


def verify_tsr(path, response, digest):
    stamp = parse_reply(openssl("ts", "-reply", "-in", response, "-text").decode(), digest)
    epoch = int(datetime.fromisoformat(stamp[:19]).replace(tzinfo=timezone.utc).timestamp())
    openssl("ts", "-verify", "-data", path, "-in", response, "-CApath", "/etc/ssl/certs",
            "-attime", str(epoch))
    # Identify the *actual* CMS signer, not just a certificate included in the response.
    token = openssl("ts", "-reply", "-in", response, "-token_out")
    with tempfile.TemporaryDirectory() as tmp:
        signer = Path(tmp) / "signer.pem"
        openssl("cms", "-verify", "-binary", "-noverify", "-inform", "DER", "-signer", signer,
                "-out", os.devnull, data=token)
        subject = openssl("x509", "-in", signer, "-noout", "-subject", "-nameopt", "multiline").decode()
        if not re.search(r"^\s*organizationName\s*= DigiCert,? Inc\.?$", subject, re.M):
            raise ValueError("Trusted timestamp signer does not identify DigiCert")
    return stamp


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated OTS proof")
    return data


def varuint(stream):
    value = 0
    for shift in range(0, 35, 7):
        byte = read_exact(stream, 1)[0]
        value |= (byte & 127) << shift
        if byte < 128:
            return value
    raise ValueError("Oversized OTS integer")


def varbytes(stream, limit):
    length = varuint(stream)
    if length > limit:
        raise ValueError("Oversized OTS payload")
    return read_exact(stream, length)


def inspect_tree(tree, digest, root_branches=None):
    """Follow the public pools' SHA-256 Merkle paths. Report attestations without trusting a chain height."""
    src = BytesIO(tree)
    leaves = []

    def visit(message, depth):
        if depth > 128 or len(message) > 4096:
            raise ValueError("Oversized OTS path")
        while True:
            tag = read_exact(src, 1)[0]
            fork = tag == 0xff
            if fork:
                tag = read_exact(src, 1)[0]
            branch_start = src.tell() - 1
            if tag == 0:
                kind = read_exact(src, 8)
                payload = BytesIO(varbytes(src, 8192))
                if kind == PENDING:
                    uri = varbytes(payload, 1000).decode("ascii")
                    if not re.fullmatch(r"https?://[A-Za-z0-9._:/-]+", uri):
                        raise ValueError("Invalid pending OTS calendar URI")
                    leaves.append(dict(status="pending", uri=uri, commitment=message.hex()))
                elif kind == BITCOIN:
                    height = varuint(payload)
                    if len(message) != 32 or height > 0xffffffff:
                        raise ValueError("Invalid Bitcoin attestation")
                    leaves.append(dict(status="bitcoin_attestation_unverified", height=height))
                else:
                    raise ValueError("Unrecognized OTS attestation; inspect with the standard ots client")
                if payload.read(1):
                    raise ValueError("Trailing OTS attestation data")
            elif tag in (0xf0, 0xf1):
                arg = varbytes(src, 4096)
                if not arg:
                    raise ValueError("Empty OTS Merkle operand")
                visit(message + arg if tag == 0xf0 else arg + message, depth + 1)
            elif tag == 0x08:
                visit(hashlib.sha256(message).digest(), depth + 1)
            else:
                raise ValueError(f"Unsupported OTS operation 0x{tag:02x}; inspect with the standard ots client")
            if depth == 0 and root_branches is not None:
                root_branches.append(tree[branch_start:src.tell()])
            if not fork:
                break

    visit(digest, 0)
    if src.read(1):
        raise ValueError("Trailing OTS proof data")
    return leaves


def inspect_ots(proof, digest):
    if not proof.startswith(HEADER + digest):
        raise ValueError("OTS header or SHA-256 digest differs from the file")
    return inspect_tree(proof[len(HEADER) + len(digest):], digest)


def post(url, payload, content_type, accept):
    with requests.post(url, data=payload, headers={"Content-Type": content_type, "Accept": accept},
                       timeout=(8, 25), allow_redirects=False, stream=True) as response:
        if response.status_code != 200:
            raise ValueError(f"{url}: HTTP {response.status_code}")
        data = bytearray()
        for chunk in response.iter_content(8192):
            data.extend(chunk)
            if len(data) > 1024 * 1024:
                raise ValueError("Oversized timestamp response")
        return bytes(data)


def calendar_proof(digest):
    branches, status = [], {}
    for calendar in CALENDARS:
        try:
            tree = post(calendar + "/digest", digest, "application/x-www-form-urlencoded",
                        "application/vnd.opentimestamps.v1")
            siblings = []
            attestations = inspect_tree(tree, digest, siblings)
        except (requests.RequestException, ValueError) as exc:
            status[calendar] = {"status": "failed", "error": str(exc)}
        else:
            branches.extend(siblings)
            status[calendar] = {"status": "accepted", "attestations": attestations}
    if not branches:
        raise ValueError("No valid OTS calendar responses: " + json.dumps(status))
    # Flatten any pre-existing root fork before encoding the combined siblings.
    proof = HEADER + digest + b"".join(b"\xff" + b for b in branches[:-1]) + branches[-1]
    inspect_ots(proof, digest)
    return proof, status


def proof_paths(path):
    return Path(str(path) + ".tsr"), Path(str(path) + ".ots")


def verify_file(path):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).digest()
    tsr, ots = proof_paths(path)
    return dict(file=path.name, sha256=digest.hex(), digicert_utc=verify_tsr(path, tsr, digest),
                ots_attestations=inspect_ots(ots.read_bytes(), digest))


def stamp_file(path):
    """Keep the earliest valid TSA response across retries, even when both OTS pools are down."""
    path = Path(path)
    tsr, ots = proof_paths(path)
    receipt = path.with_name("timestamp_receipt.json" if path.name in ("protocol_manifest.json", "cohort_manifest.json")
                             else path.name + ".receipt.json")
    lock = os.open(path.parent, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp)
            digest = hashlib.sha256(path.read_bytes()).digest()
            if receipt.exists():
                old = json.loads(receipt.read_text())
                if (old["file"], old["sha256"]) != (path.name, digest.hex()):
                    raise ValueError("Directory already contains a receipt for different content")
            if not tsr.exists():
                query = openssl("ts", "-query", "-data", path, "-no_nonce", "-sha256", "-cert")
                raw = post(TSA, query, "application/timestamp-query", "application/timestamp-reply")
                staged = stage / "reply"
                staged.write_bytes(raw)
                verify_tsr(path, staged, digest)
                staged.rename(tsr)
            else:
                verify_tsr(path, tsr, digest)
            if not ots.exists():
                proof, calendars = calendar_proof(digest)
                staged = stage / "proof"
                staged.write_bytes(proof)
                staged.rename(ots)
            elif receipt.exists():
                calendars = old["ots_calendars"]
            else:
                calendars = {"recovered": "See pending URIs in the proof; original submission status unavailable"}
            result = verify_file(path)
            result["ots_calendars"] = calendars
            staged = stage / "receipt"
            staged.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            if not receipt.exists() or staged.read_bytes() != receipt.read_bytes():
                staged.replace(receipt)
            return result
    finally:
        os.close(lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    argv = sys.argv[1:]
    if argv and argv[0] in ("--verify", "--upgrade"):
        argv[0] = argv[0][2:]
    parser.add_argument("operation", choices=("stamp", "verify", "upgrade"))
    parser.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.operation == "upgrade":
            if args.file.suffix != ".ots" or not args.file.is_file():
                raise ValueError("Expected an existing .ots proof")
            quoted = shlex.quote(str(args.file))
            print(f"Use the OpenTimestamps client:\nots upgrade {quoted}\nots verify {quoted}")
        else:
            result = stamp_file(args.file) if args.operation == "stamp" else verify_file(args.file)
            print(json.dumps(result, indent=2))
    except (OSError, ValueError, requests.RequestException, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Timestamp operation failed: {exc}\n")


if __name__ == "__main__":
    main()
