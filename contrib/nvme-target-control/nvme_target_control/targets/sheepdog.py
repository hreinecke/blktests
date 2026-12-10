# SPDX-License-Identifier: GPL-3.0+
# Copyright (c) 2026 SUSE LLC and contributors
"""A sheepdog cluster exporting its VDIs over NVMe-oF.

The sheep daemons export VDIs as NVMe namespaces when they are started
with '-i' (see sheep(8)). The target configures the cluster with the dog
client, which talks to a sheep over the network, so no channel is needed.
[target] options:

  host       address of a sheep, default 127.0.0.1
  port       sheep port, default 7000
  dog        the dog binary, default 'dog'
  vdi_size   size of the namespace VDI, default 1G
  cache_dir  default ~/.cache/nvme-target-control

sheep maps the NVMe objects to VDIs:

  subsystem  an ACL named after the subsystem NQN
  namespace  a VDI in the ACL; setup creates the VDI SUBSYSNQN-nsN with
             the namespace UUID, which sheep reports, and adds it to the
             ACL as NSID N
  host       a member of the ACL; the DH-HMAC-CHAP keys of a host are
             stored in a VDI named after the host NQN, per subsystem,
             along with the hash and DH group sheep selects

Cleanup denies all hosts access to the ACL, removes the host, deletes the
namespace VDIs and deletes the ACL; sheep disconnects the controllers of
the hosts an ACL doesn't allow, and unregisters the namespace and the
subsystem from its NVMe target when their VDIs are deleted. dog can't
delete a single DH-HMAC-CHAP key, so cleanup deletes the key VDI of the
host if all its keys belong to the subsystem; sheep uses the first key it
finds for a host and subsystem, so a stale key would break the next test.

The ports are the NVMe ports of the sheep, which their '-i' option sets,
numbered 1 to N in the order of 'dog node list'. Every subsystem is
reachable on all of them. traddr and trsvid default to the port of the
sheep at 'host'. The target caches the ports in cache_dir, setup refreshes
the cache. Ports can't be added or removed.

An NVMe/TCP port of sheep accepts connections with and without TLS, like
a port of a kernel target with TLS not required, so the target can't set
up ports which require TLS. setup imports the TLS key of the host for the
subsystem with 'dog nvme psk import', which makes sheep use it for the
TLS handshake and announce TLS in the discovery log entries of the
subsystem for the host. Without a TLS key, the host can still connect
with TLS using the PSK secure concatenation generates.

add-ns creates another namespace VDI and adds it to the ACL, del-ns
deletes the VDI with that NSID in the ACL, which makes sheep unregister
the namespace. set-ns disables a namespace by removing its VDI from the
ACL, which makes sheep unregister the namespace too, and enables it by
adding the VDI back with the same NSID. The VDI of a disabled namespace
is the VDI SUBSYSNQN-nsN outside any ACL, which 'dog vdi list -A any'
finds, so set-ns can add it back and del-ns and cleanup can delete it.

set-host changes the keys, the hash and the DH group of the host for
every subsystem setup created whose ACL lists the host, or for every
subsystem listing the host if setup created none, as sheep stores them
per subsystem. sheep reads them again whenever the host authenticates.
The target keeps the subsystems setup created in cache_dir.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..target import (
    DHCHAP_DHGROUPS,
    DHCHAP_HASHES,
    Namespace,
    Port,
    Subsystem,
    Target,
    dhchap_features,
    resolve,
)

# The exit codes of dog, see include/exits.h
EXIT_EXISTS = 3
EXIT_MISSING = 5


class DogError(OSError):
    """A dog command failed, returncode is its exit code."""

    def __init__(self, message: str, returncode: int) -> None:
        super().__init__(message)
        self.returncode = returncode
        # what dog printed on stderr, if the caller captured it
        self.stderr = ''


class SheepdogTarget(Target):
    """sheepdog cluster with NVMe-oF enabled sheep daemons."""

    # sheep supports reservations on every namespace
    extra_features = ('nsid', 'tls', 'resv') + dhchap_features(
        DHCHAP_HASHES + DHCHAP_DHGROUPS
    )

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        self.host = str(config.get('host', '127.0.0.1'))
        self.port = str(config.get('port', 7000))
        cache = Path(
            config.get('cache_dir', '~/.cache/nvme-target-control')
        ).expanduser()
        self.cache_file = cache / f'sheepdog-{self.host}-{self.port}.json'
        # The subsystems setup created and cleanup didn't remove yet
        self.subsys_file = (
            cache / f'sheepdog-{self.host}-{self.port}-subsystems'
        )

    def _subsystems(self) -> set[str]:
        """Return the subsystems setup created."""
        try:
            return set(self.subsys_file.read_text().split())
        except FileNotFoundError:
            return set()

    def _set_subsystem(self, subsysnqn: str, created: bool) -> None:
        subsystems = self._subsystems()
        if created:
            subsystems.add(subsysnqn)
        else:
            subsystems.discard(subsysnqn)
        self.subsys_file.parent.mkdir(parents=True, exist_ok=True)
        self.subsys_file.write_text(''.join(f'{n}\n' for n in subsystems))

    @staticmethod
    def _parse_nid(nid: str) -> tuple[str, str, str]:
        """Split 'tcp ip:ADDR port:PORT' into transport, address, port."""
        transport, *fields = nid.split()
        attrs = dict(f.split(':', 1) for f in fields if ':' in f)
        return transport, attrs['ip'], attrs['port']

    def _ports(self, refresh: bool = False) -> list[dict[str, Any]]:
        """Return the NVMe ports of the sheep, cached in cache_file."""
        if not refresh:
            try:
                ports: list[dict[str, Any]] = json.loads(
                    self.cache_file.read_text()
                )
                return ports
            except (OSError, ValueError):
                pass
        ports = []
        for node in self._dog_json('node', 'list'):
            if 'io_nid' not in node:
                # This sheep doesn't export VDIs over NVMe
                continue
            transport, traddr, trsvcid = self._parse_nid(node['io_nid'])
            _, addr, port = self._parse_nid(node['nid'])
            ports.append(
                {
                    # RDMA ports name the RDMA mode, e.g. 'rocev2'
                    'trtype': 'tcp' if transport == 'tcp' else 'rdma',
                    'traddr': traddr,
                    'trsvcid': trsvcid,
                    'node': f'{addr}:{port}',
                }
            )
        if not ports:
            raise DogError('no sheep exports VDIs over NVMe', 0)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_text(json.dumps(ports))
        return ports

    def _default_port(self) -> dict[str, Any]:
        """Return the NVMe port of the sheep at 'host'."""
        ports = self._ports()
        node = f'{resolve(self.host)}:{self.port}'
        return next((p for p in ports if p['node'] == node), ports[0])

    def trtype(self) -> str:
        return str(self._default_port()['trtype'])

    def traddr(self) -> str:
        return str(self._default_port()['traddr'])

    def trsvid(self) -> str:
        return str(self._default_port()['trsvcid'])

    def _dog(
        self, *args: str, quiet: bool = False, capture: bool = False
    ) -> str:
        """Run dog against the sheep, return what it printed on stdout.

        Its stderr is passed through unless quiet, or kept in the DogError
        with capture.
        """
        dog = str(self.config.get('dog', 'dog'))
        cmd = [dog, *args, '-a', self.host, '-p', self.port]
        try:
            ret = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=(
                    subprocess.PIPE
                    if capture
                    else subprocess.DEVNULL
                    if quiet
                    else None
                ),
                text=True,
                check=False,
            )
        except FileNotFoundError:
            raise DogError(
                f"can't run '{dog}', set 'dog' in [target]", 0
            ) from None
        if ret.returncode:
            err = DogError(
                f'{" ".join(cmd)} failed with exit code {ret.returncode}',
                ret.returncode,
            )
            err.stderr = ret.stderr or ''
            raise err
        return ret.stdout

    def _dog_json(self, *args: str) -> Any:
        return json.loads(self._dog(*args, '-j', quiet=True))

    @staticmethod
    def _ns_vdi(subsysnqn: str, nsid: int) -> str:
        return f'{subsysnqn}-ns{nsid}'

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
        self, hostnqn: str, subsysnqn: str, key: str, ctrl: bool
    ) -> None:
        """Set the DH-HMAC-CHAP key of the host or the controller.

        -f replaces the key the host has for the subsystem, which sheep
        would use instead of a second one.
        """
        args = ['nvme', 'dhchap', 'import', hostnqn, key.strip(), '-f']
        if ctrl:
            args.append('-c')
        self._dog(*args, '-A', subsysnqn)

    def setup(
        self, subsys: Subsystem, nr_ports: int = 1, tls: str = 'none'
    ) -> None:
        if nr_ports != 1:
            raise self._not_implemented(f'{nr_ports} ports')
        if tls == 'required':
            raise self._not_implemented('ports which require TLS')
        self._ports(refresh=True)
        # Fails if the subsystem exists, which must then stay as it is
        self._dog('acl', 'create', subsys.nqn)
        self._set_subsystem(subsys.nqn, True)
        try:
            self.add_ns(subsys.nqn, subsys.ns)
            self._dog('acl', 'add', 'member', subsys.nqn, subsys.hostnqn)
            if subsys.hostkey:
                self._import_key(
                    subsys.hostnqn, subsys.nqn, subsys.hostkey, ctrl=False
                )
            if subsys.ctrlkey:
                self._import_key(
                    subsys.hostnqn, subsys.nqn, subsys.ctrlkey, ctrl=True
                )
            if tls != 'none' and subsys.tlskey:
                self._dog(
                    'nvme',
                    'psk',
                    'import',
                    subsys.hostnqn,
                    subsys.tlskey.strip(),
                    '-A',
                    subsys.nqn,
                )
        except (OSError, ValueError):
            self.cleanup(subsys.nqn)
            raise

    def add_ns(self, subsysnqn: str, ns: Namespace) -> None:
        vdi = self._ns_vdi(subsysnqn, ns.nsid)
        self._dog(
            'vdi',
            'create',
            vdi,
            str(self.config.get('vdi_size', '1G')),
            '-u',
            ns.uuid,
        )
        self._dog('acl', 'add', 'vdi', subsysnqn, vdi, '-n', str(ns.nsid))

    def _ns_vdi_in_acl(self, subsysnqn: str, nsid: int) -> str | None:
        """Return the VDI of namespace nsid in the ACL, if any."""
        acl = self._acl(subsysnqn)
        if acl is None:
            raise ValueError(f'no subsystem {subsysnqn}')
        for vdi in acl.get('vdi', []):
            # dog lists an empty slot as {}, or without a name
            if vdi.get('nsid') == nsid and vdi.get('name'):
                return str(vdi['name'])
        return None

    def _vdis_outside_acl(self, *names: str) -> list[str]:
        """Return the VDIs which aren't in any ACL, of names or all."""
        return [
            str(r['name'])
            for r in self._dog_json('vdi', 'list', '-A', 'any', *names)
            if 'acl_id' not in r and not r.get('is_snapshot')
        ]

    def _disabled_ns_vdi(self, subsysnqn: str, nsid: int) -> str:
        """Return the VDI of the disabled namespace nsid."""
        vdi = self._ns_vdi(subsysnqn, nsid)
        if vdi not in self._vdis_outside_acl(vdi):
            raise ValueError(f'subsystem {subsysnqn} has no namespace {nsid}')
        return vdi

    def del_ns(self, subsysnqn: str, nsid: int) -> None:
        vdi = self._ns_vdi_in_acl(subsysnqn, nsid)
        if vdi is not None:
            # Deleting the VDI makes sheep unregister the namespace
            self._delete_vdi(vdi, '-A', subsysnqn)
        else:
            self._delete_vdi(self._disabled_ns_vdi(subsysnqn, nsid))

    def set_ns(self, subsysnqn: str, nsid: int, enable: bool) -> None:
        acl = self._acl(subsysnqn)
        if acl is None:
            raise ValueError(f'no subsystem {subsysnqn}')
        vdi = self._ns_vdi(subsysnqn, nsid)
        # Let dog decide whether the namespace is enabled: it marks the
        # VDI busy first, so a concurrent set-ns of the namespace waits
        # instead of seeing its half-done change. Like writing 'enable' of
        # a kernel target, setting the state the namespace has succeeds.
        try:
            if enable:
                self._dog(
                    'acl', 'add', 'vdi', subsysnqn, vdi, '-n', str(nsid),
                    capture=True,
                )
            else:
                # sheep unregisters the namespace before it lets the VDI
                # go, dog waits for that
                self._dog(
                    'acl', 'remove', 'vdi', subsysnqn, vdi, capture=True
                )
        except DogError as e:
            if e.returncode == (EXIT_EXISTS if enable else EXIT_MISSING):
                return
            sys.stderr.write(e.stderr)
            if not self._is_ns_vdi(vdi, int(acl['vdi_id'])):
                raise ValueError(
                    f'subsystem {subsysnqn} has no namespace {nsid}'
                ) from e
            raise

    def _is_ns_vdi(self, vdi: str, acl_id: int) -> bool:
        """Return whether vdi is in the ACL acl_id or in no ACL.

        Unlike the VDI table of the ACL, the ACL id in the inode of the
        VDI doesn't change before the change of its ACL is done.
        """
        return any(
            r['name'] == vdi
            and r.get('acl_id', acl_id) == acl_id
            and not r.get('is_snapshot')
            for r in self._dog_json('vdi', 'list', '-A', 'any', vdi)
        )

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
        self._cleanup_acl(subsysnqn)
        self._set_subsystem(subsysnqn, False)
        # The VDIs of the disabled namespaces are out of the ACL
        prefix = self._ns_vdi(subsysnqn, 0)[:-1]
        for vdi in self._vdis_outside_acl():
            if vdi.startswith(prefix) and vdi[len(prefix):].isdigit():
                self._delete_vdi(vdi)

    def _cleanup_acl(self, subsysnqn: str) -> None:
        acl = self._acl(subsysnqn)
        if acl is None:
            return
        # Deny all hosts first: sheep disconnects their controllers, so
        # I/O in flight fails with a transport error and the hosts retry
        # it, like when the subsystem is removed from the port of a
        # kernel target. Deleting the namespace first would fail it with
        # Invalid Namespace instead. Removing the hosts alone isn't
        # enough, an ACL without members allows any host, so a host
        # could reconnect before the namespace is gone.
        self._dog('acl', 'deny', subsysnqn)
        for hostnqn in acl['member']:
            self._dog('acl', 'remove', 'member', subsysnqn, hostnqn)
            self._remove_keys(hostnqn, subsysnqn)
        # Deleting a VDI makes the NVMe target of every sheep unregister
        # its namespace.
        for vdi in acl.get('vdi', []):
            if vdi.get('name'):
                self._delete_vdi(str(vdi['name']), '-A', subsysnqn)
        self._dog('acl', 'delete', subsysnqn)

    def _host_acls(self, hostnqn: str) -> list[str]:
        """Return the subsystems whose ACL lists the host."""
        try:
            records = self._dog_json('acl', 'list')
        except DogError:
            return []
        return [
            str(r['name'])
            for r in records
            if hostnqn in r.get('member', [])
        ]

    def set_host(self, hostnqn: str, attrs: dict[str, str]) -> None:
        acls = self._host_acls(hostnqn)
        if not acls:
            raise ValueError(f'no subsystem allows host {hostnqn}')
        # Only the subsystems setup created, if any: the keys of the host
        # for another one would keep cleanup from removing them
        subsystems = self._subsystems()
        for acl in [a for a in acls if a in subsystems] or acls:
            # The hash and the DH group are stored with the host key,
            # so import it first
            if 'hostkey' in attrs:
                self._import_key(hostnqn, acl, attrs['hostkey'], ctrl=False)
            if 'ctrlkey' in attrs:
                self._import_key(hostnqn, acl, attrs['ctrlkey'], ctrl=True)
            args = []
            if 'hash' in attrs:
                # dog takes 'hmac(sha256)' like a kernel target
                args += ['-H', attrs['hash']]
            if 'dhgroup' in attrs:
                args += ['-D', attrs['dhgroup']]
            if args:
                self._dog('nvme', 'dhchap', 'set', hostnqn, '-A', acl, *args)

    # Ports: the NVMe ports of the sheep

    def list_ports(self, subsysnqn: str) -> list[str]:
        if self._acl(subsysnqn) is None:
            return []
        # The 'io_nid' of each sheep in 'dog node list -j' is its NVMe
        # port; this also refreshes the ports show_port reads.
        ports = self._ports(refresh=True)
        return [str(i) for i in range(1, len(ports) + 1)]

    def show_port(self, port: str) -> Port:
        ports = self._ports()
        if not port.isdigit() or not 1 <= int(port) <= len(ports):
            raise ValueError(f'no port {port}')
        p = ports[int(port) - 1]
        return Port(str(p['trtype']), str(p['traddr']), str(p['trsvcid']))
