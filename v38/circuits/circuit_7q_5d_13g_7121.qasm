OPENQASM 3.0;
include "stdgates.inc";
gate cu3(p0, p1, p2) _gate_q_0, _gate_q_1 {
  p(0.5*p1 + 0.5*p2) _gate_q_0;
  p((-0.5)*p1 + 0.5*p2) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  U((-0.5)*p0, 0, (-0.5)*p1 - 0.5*p2) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
  U(0.5*p0, p1, 0) _gate_q_1;
}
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
qubit[7] q;
cu3(2.259868974197837, 5.283760089000769, 4.454300083196231) q[4], q[0];
crz(1.4569966588808203) q[4], q[5];
rz(2.2014595483716297) q[4];
t q[1];
t q[5];
p(0.40547028452837947) q[0];
rz(1.342125929670442) q[6];
cx q[0], q[1];
rxx(5.52532704790529) q[3], q[0];
p(6.135645930045382) q[1];
sxdg q[5];
tdg q[2];
h q[5];
