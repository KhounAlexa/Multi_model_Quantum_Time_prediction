OPENQASM 3.0;
include "stdgates.inc";
qubit[4] q;
ry(4.571361531587292) q[1];
z q[2];
sdg q[1];
rz(0.8788277095660888) q[2];
sx q[1];
