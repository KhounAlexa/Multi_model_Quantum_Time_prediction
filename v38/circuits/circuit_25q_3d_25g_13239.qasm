OPENQASM 3.0;
include "stdgates.inc";
gate rxx(p0) _gate_q_0, _gate_q_1 {
  h _gate_q_0;
  h _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  h _gate_q_1;
  h _gate_q_0;
}
gate sxdg _gate_q_0 {
  s _gate_q_0;
  h _gate_q_0;
  s _gate_q_0;
}
gate rzz(p0) _gate_q_0, _gate_q_1 {
  cx _gate_q_0, _gate_q_1;
  rz(p0) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
}
qubit[25] q;
cx q[12], q[6];
rx(4.35996634310518) q[21];
x q[19];
rx(3.2588544957873524) q[23];
h q[6];
rz(2.3177313105950286) q[11];
rz(1.2909846036799293) q[16];
cry(4.5951196487585895) q[24], q[9];
ry(5.534683864606538) q[12];
rxx(0.41758752564662877) q[10], q[1];
s q[17];
sxdg q[22];
t q[11];
sxdg q[14];
ccx q[22], q[19], q[16];
p(4.405636463436799) q[18];
U(5.775529006906177, 0.12931490212375263, 0.9282794241367305) q[21];
s q[20];
cx q[7], q[15];
cx q[4], q[17];
rx(4.137419967124109) q[23];
rzz(3.2575532143520762) q[20], q[17];
t q[2];
sdg q[0];
p(0.8489894130335148) q[16];
