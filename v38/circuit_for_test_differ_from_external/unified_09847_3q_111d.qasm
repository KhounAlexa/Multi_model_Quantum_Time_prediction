OPENQASM 3.0;
include "stdgates.inc";
gate cu3(p0, p1, p2) _gate_q_0, _gate_q_1 {
  p(0.5*p2 + 0.5*p1) _gate_q_0;
  p(0.5*p2 - 0.5*p1) _gate_q_1;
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
qubit[3] q;
cu3(1.1546013767115486, 5.518218480367606, 4.426031862187704) q[1], q[0];
swap q[1], q[0];
rxx(3.8169058898287513) q[1], q[0];
cu3(0.5488351501900569, 2.7917381231870224, 1.5716244500942071) q[0], q[1];
swap q[1], q[2];
cu3(5.21824526479393, 4.329285194823866, 6.212827420630744) q[0], q[1];
rxx(0.8920382645547185) q[1], q[2];
