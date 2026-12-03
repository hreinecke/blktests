# SPDX-License-Identifier: GPL-3.0+
# Copyright (c) 2026 SUSE LLC and contributors
"""A sheepdog cluster exporting its VDIs over NVMe-oF.

The sheep daemons export VDIs as NVMe namespaces when they are started
with '-i' (see sheep(8)). The target configures the cluster with the dog
client, which talks to a sheep over the network, so no channel is needed.
[target] options:

  host      address of a sheep, default 127.0.0.1
  port      sheep port, default 7000
  dog       the dog binary, default 'dog'
  vdi_size  size of the namespace VDI, default 1G

sheep maps the NVMe objects to VDIs:

  subsystem  an ACL named after the subsystem NQN
  namespace  a VDI in the ACL; setup creates the VDI SUBSYSNQN-ns1 with
             the subsystem UUID, which sheep reports as namespace UUID
  host       a member of the ACL; the DH-HMAC-CHAP keys of a host are
             stored in a VDI named after the host NQN

Cleanup deletes the namespace VDI, removes the host and deletes the ACL;
sheep unregisters the namespace and the subsystem from its NVMe target
when their VDIs are deleted. dog can't delete a single DH-HMAC-CHAP key,
so cleanup deletes the key VDI of the host if all its keys belong to the
subsystem; sheep uses the first key it finds for a host and subsystem, so
a stale key would break the next test.

Each sheep listens on the port its '-i' option names, so the target
doesn't implement the port commands: blktests connects to traddr and
trsvid, the address of 'host' and 4420 unless set. The TLS mode is a sheep
option, too, and sheep negotiates the DH-HMAC-CHAP hash and DH group, so
set-host isn't implemented either.
"""

import json
import subprocess
from typing import Any

from ..target import (
    DHCHAP_DHGROUPS,
    DHCHAP_HASHES,
    Subsystem,
    Target,
    dhchap_features,
    resolve,
)

# The exit codes of dog, see include/exits.h
EXIT_MISSING = 5


class DogError(OSError):
    """A dog command failed, returncode is its exit code."""

    def __init__(self, message: str, returncode: int) -> None:
        super().__init__(message)
        self.returncode = returncode


class SheepdogTarget(Target):
    """sheepdog cluster with NVMe-oF enabled sheep daemons."""

    extra_features = dhchap_features(DHCHAP_HASHES + DHCHAP_DHGROUPS)

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.host = str(config.get('host', '127.0.0.1'))

    def traddr(self) -> str:
        return resolve(self.host)

    def _dog(self, *args: str, quiet: bool = False) -> str:
        """Run dog against the sheep, return what it printed on stdout.

        Its stderr is passed through unless quiet.
        """
        cmd = [
            str(self.config.get('dog', 'dog')),
            *args,
            '-a',
            self.host,
            '-p',
            str(self.config.get('port', 7000)),
        ]
        ret = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL if quiet else None,
            text=True,
            check=False,
        )
        if ret.returncode:
            raise DogError(
                f'{" ".join(cmd)} failed with exit code {ret.returncode}',
                ret.returncode,
            )
        return ret.stdout

    def _dog_json(self, *args: str) -> Any:
        return json.loads(self._dog(*args, '-j', quiet=True))

    @staticmethod
    def _ns_vdi(subsysnqn: str) -> str:
        return f'{subsysnqn}-ns1'

    def _acl(self, subsysnqn: str) -> dict[str, Any] | None:
        """Return the 'acl list' record of the subsystem's ACL."""
        try:
            records = self._dog_json('acl', 'list', subsysnqn)
        except DogError:
            return None
        for record in records:
            # An ACL has members, an ordinary VDI of that name doesn't
            if record.get('name') == subsysnqn and 'member' in record:
                return dict(record)
        return None

    def _keys(self, hostnqn: str) -> list[dict[str, Any]]:
        """Return the TLS PSKs and DH-HMAC-CHAP keys of the host."""
        keys: list[dict[str, Any]] = []
        for kind in ('psk', 'dhchap'):
            try:
                keys += self._dog_json('nvme', kind, 'list', hostnqn)
            except DogError:
                # No key VDI for the host
                return []
        return keys

    def _import_key(
        self, subsys: Subsystem, key: str, ctrl: bool
    ) -> None:
        # The key of the controller is stored with the NQNs swapped.
        hostnqn, subsysnqn = subsys.hostnqn, subsys.nqn
        if ctrl:
            hostnqn, subsysnqn = subsysnqn, hostnqn
        for k in self._keys(subsys.hostnqn):
            if (
                not k.get('protocol', '').startswith('DHHC-')
                or k.get('hostnqn') != hostnqn
                or k.get('subsysnqn') != subsysnqn
            ):
                continue
            if f'{k["protocol"]}:{k["key"]}:' == key.strip():
                return
            # sheep would use the old key
            raise ValueError(
                f'{subsys.hostnqn} has another DH-HMAC-CHAP key for '
                f'{subsys.nqn}'
            )
        args = ['nvme', 'dhchap', 'import', subsys.hostnqn, key]
        if ctrl:
            args.append('-c')
        self._dog(*args, '-A', subsys.nqn)

    def setup(
        self, subsys: Subsystem, nr_ports: int = 1, tls: str = 'none'
    ) -> None:
        if nr_ports != 1:
            raise self._not_implemented(f'{nr_ports} ports')
        if tls != 'none':
            raise self._not_implemented('TLS')
        ns = self._ns_vdi(subsys.nqn)
        # Fails if the subsystem exists, which must then stay as it is
        self._dog('acl', 'create', subsys.nqn)
        try:
            self._dog(
                'vdi',
                'create',
                ns,
                str(self.config.get('vdi_size', '1G')),
                '-u',
                subsys.uuid,
            )
            self._dog('acl', 'add', 'vdi', subsys.nqn, ns)
            self._dog('acl', 'add', 'member', subsys.nqn, subsys.hostnqn)
            if subsys.hostkey:
                self._import_key(subsys, subsys.hostkey, ctrl=False)
            if subsys.ctrlkey:
                self._import_key(subsys, subsys.ctrlkey, ctrl=True)
        except (OSError, ValueError):
            self.cleanup(subsys.nqn)
            raise

    def _delete_vdi(self, name: str, *args: str) -> None:
        try:
            self._dog('vdi', 'delete', name, *args, quiet=True)
        except DogError as e:
            if e.returncode != EXIT_MISSING:
                raise

    def _remove_keys(self, hostnqn: str, subsysnqn: str) -> None:
        """Delete the key VDI of the host if only subsysnqn uses it."""
        keys = self._keys(hostnqn)
        if not keys:
            return
        if all(subsysnqn in (k['hostnqn'], k['subsysnqn']) for k in keys):
            self._delete_vdi(hostnqn)

    def cleanup(self, subsysnqn: str) -> None:
        ns = self._ns_vdi(subsysnqn)
        acl = self._acl(subsysnqn)
        if acl is None:
            # setup might have failed before adding the VDI to the ACL
            self._delete_vdi(ns)
            return
        # The NVMe target of every sheep registers with the VDIs in the
        # ACL, so sheep refuses 'acl remove vdi'. Deleting the VDI makes
        # the targets unregister the namespace.
        for vdi in acl.get('vdi', []):
            if vdi.get('name') == ns:
                self._delete_vdi(ns, '-A', subsysnqn)
        for hostnqn in acl['member']:
            self._dog('acl', 'remove', 'member', subsysnqn, hostnqn)
            self._remove_keys(hostnqn, subsysnqn)
        self._dog('acl', 'delete', subsysnqn)
