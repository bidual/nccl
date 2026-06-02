# NCCL for direct-connect DGX Spark rings

Three DGX Sparks, each cabled straight to the other two with ConnectX-7, no switch in the middle. Stock NCCL won't run an RDMA collective over that wiring. This fork does, at about 130 Gbps all-reduce.

## Why stock NCCL can't

Each GB10 box has two 200GbE ports. Wire three boxes into a triangle and you hit a graph problem.

NCCL pairs NICs by index: rank A's HCA[k] talks to rank B's HCA[k], the same slot on both ends. That works behind a switch, where any port can reach any other port. Direct cabling breaks it.

Walk the ring and the ports can't be 2-colored. At least one link ends up index-crossed: port 0 on one side, port 1 on the other. NCCL's same-index pairing then tries to connect two NICs that sit on different subnets, the queue pair never reaches RTR, and the job dies with `ibv_modify_qp ... Connection timed out`.

This is the odd cycle, not a config you forgot. Label each node's forward-facing NIC set `S_i`. A ring that connects needs `S_{i+1} = ¬S_i` at every hop. Go all the way around an N-node ring and you need `S_1 = ¬ᴺ(S_1)`. Even N is consistent. Odd N would need `S_1 = ¬S_1`, which no set satisfies. Three is odd. (Four nodes in a ring would satisfy the algebra, but then the diagonals aren't cabled, which is a different problem.)

## What's in here

Two layers on top of NVIDIA NCCL.

The first is subnet-aware device selection, from [zyang-dev/nccl](https://github.com/zyang-dev/nccl) (`fab1850`, branch `dgxspark-3node-ring`). Instead of pairing by index, pick the local NIC that shares a subnet with the peer. The listener puts its NIC GIDs in the connection handle; the connector matches by subnet. The index-crossed link now joins the right two NICs and the ring comes up. Turn it on with `NCCL_IB_SUBNET_AWARE_ROUTING=1`.

That gets you RDMA on the ring, but only about 105 Gbps, because it uses just one of each node's two same-direction ports. Single rail.

The second layer is dual-rail, and it's what this fork adds. Each node has two ports facing each neighbor, one per card. Using both took two changes:

- The listener now broadcasts every physical NIC's GID, not just the merged virtual device's. On a cross-wired ring NCCL fuses ports by card (f0+f1), but those two ports face different neighbors, so the fused device only advertises one reachable subnet. Broadcasting all of them lets the connector see both same-direction subnets.
- `ncclIbFindDevBySubnet` stops returning the first match. It gathers every fully-reachable device, prefers the ones with the most matching ports, and round-robins across them. Channels spread over both ports. The accept side follows whichever subnet the sender chose, so the two ends agree without coordination.

Result: about 130 Gbps, both ports carrying traffic, zero QP errors.

## Numbers

3x DGX Spark (GB10, sm_121), ConnectX-7 200GbE, NCCL 2.29.7, all-reduce 256 MB, bus bandwidth:

| config | busbw |
|---|---|
| TCP socket (`NCCL_IB_DISABLE=1`) | 73 Gbps |
| RDMA, subnet-aware, single-rail | 105 Gbps |
| **RDMA, dual-rail (this fork)** | **~130 Gbps** |

A 2-node RDMA all-reduce on the same boxes tops out at 140 Gbps, so the 3-node ring lands within about 7% of the two-node number.

### Where the ceiling actually is

Don't expect 200. That's the wire rate, and the wire isn't what limits you. The PCIe5 x4 host link in front of each port is. From `ib_write_bw`:

- one port, one direction: **107 Gbps** (PCIe5 x4 caps it long before the 200GbE link fills)
- one port, both directions: **155 Gbps total**, not 214, because RDMA reads contend on the PCIe read path
- two ports, both directions: about 327 Gbps total, or roughly **163 Gbps per direction**

An all-reduce runs both directions at once, so 163/dir is the ceiling that matters, not the 195.6 you'd clock one-way. Dual-rail at 130 sits around 80% of it. The rest is NCCL overhead: reduction, protocol framing, and host staging. The staging is there because GPUDirect RDMA is off on this platform (`nvidia_peermem` won't load on GB10's unified memory, and the dma-buf path doesn't engage). Get GDR working and there may be another 10% to claim.

## How to run it

Build the normal NCCL way (needs `nvcc`):

```
make -j src.build CUDA_HOME=/usr/local/cuda
```

Set these on every rank:

```
NCCL_IB_DISABLE=0
NCCL_IB_SUBNET_AWARE_ROUTING=1
NCCL_IB_SUBNET_PREFIX_LEN=24
NCCL_IB_MERGE_NICS=0          # let the round-robin spread; don't fuse ports by card
NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0,rocep1s0f1,roceP2p1s0f1
NCCL_IB_GID_INDEX=3           # RoCEv2
NCCL_CROSS_NIC=2
NCCL_SOCKET_IFNAME=<mgmt iface>   # bootstrap only
```

Wire each of the six links (two per edge) on its own /24, RoCEv2. Bootstrap rides a shared management interface; the RDMA data plane stays on the direct links.

In testing, `NCCL_IB_QPS_PER_CONNECTION=1` with about 256 MB messages was fastest. Raising QPs per connection made it slower.

## Caveats

- This is only for direct-connect rings with no switch. If you have a switch, skip all of it. NCCL's normal rail pairing already works.
- Run on three GB10 boxes. The selection logic keys off subnets rather than a hardcoded map, so it isn't pinned to three nodes, but three is what's been tested.
- GDR is off on this platform, so you pay host-staging overhead. See above.

## Credits

- [NVIDIA NCCL](https://github.com/NVIDIA/nccl): upstream, Apache-2.0.
- [zyang-dev/nccl](https://github.com/zyang-dev/nccl) `fab1850`: the subnet-aware routing this is built on.
- Dual-rail layer: this fork.

Licensed Apache-2.0, same as NCCL. The modified files (`src/transport/net_ib/connect.cc`, `src/include/plugin/nccl_net.h`, `plugins/net/example/nccl/net.h`) carry change notices per Apache-2.0 §4(b).
