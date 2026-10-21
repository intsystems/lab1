"""Computational DAG for sinusoidally modulated compressibility."""
from graph_builder import GraphBuilder


def build_modulated_acoustic_graph():
    """Expand modulation and pressure-source terms into elementary operations."""
    b = GraphBuilder()
    variables = [
        ('t', '$t$', 12), ('p', '$p$', 0),
        ('u', '$u$', -2), ('v', '$v$', -4),
    ]
    parameters = [
        ('Omega', r'$\Omega$', 14), ('phase', r'$\phi$', 10),
        ('epsilon', r'$\varepsilon$', 8), ('one', '$1$', 6),
        ('K0', '$K_0$', 4), ('rho', r'$\rho$', -10),
    ]
    for name, label, y in variables:
        b.add_variable(name, label, (0, y))
    for name, label, y in parameters:
        b.add_parameter(name, label, (0, y))
    # Every interior node performs a single unary or binary operation.
    operations = [
        ('d_dx_u', r'$\partial/\partial x$', (1, -2), ['u']),
        ('d_dy_v', r'$\partial/\partial y$', (1, -4), ['v']),
        ('d_dx_p', r'$\partial/\partial x$', (2, -6), ['p']),
        ('d_dy_p', r'$\partial/\partial y$', (2, -8), ['p']),
        ('omega_t', r'$\times$', (1, 13), ['Omega', 't']),
        ('angle', '$+$', (2, 11), ['omega_t', 'phase']),
        ('sin', r'$\sin$', (3, 12), ['angle']),
        ('cos', r'$\cos$', (3, 8), ['angle']),
        ('epsilon_sin', r'$\times$', (4, 12), ['epsilon', 'sin']),
        ('epsilon_omega', r'$\times$', (2, 6), ['epsilon', 'Omega']),
        ('b', '$+$', (5, 12), ['one', 'epsilon_sin']),
        ('b_dot', r'$\times$', (4, 8), ['epsilon_omega', 'cos']),
        ('inv_b', '$1/x$', (6, 12), ['b']),
        ('K_effective', r'$\times$', (7, 6), ['K0', 'inv_b']),
        ('gamma', r'$\times$', (7, 10), ['b_dot', 'inv_b']),
        ('divergence', '$+$', (2, -3), ['d_dx_u', 'd_dy_v']),
        ('inv_rho', '$1/x$', (2, -10), ['rho']),
        ('mul_pressure', r'$\times$', (8, 2), ['K_effective', 'divergence']),
        ('neg_pressure', '$-$', (9, 2), ['mul_pressure']),
        ('mul_source', r'$\times$', (8, 8), ['gamma', 'p']),
        ('neg_source', '$-$', (9, 8), ['mul_source']),
        ('add_pressure_rhs', '$+$', (10, 5), ['neg_pressure', 'neg_source']),
        ('mul_u', r'$\times$', (8, -6), ['inv_rho', 'd_dx_p']),
        ('neg_u', '$-$', (9, -6), ['mul_u']),
        ('mul_v', r'$\times$', (8, -10), ['inv_rho', 'd_dy_p']),
        ('neg_v', '$-$', (9, -10), ['mul_v']),
    ]
    for name, label, pos, _ in operations:
        b.add_operation(name, label, pos)
    for name, label, y in [
        ('dpdt', r'$\partial_t p$', 5),
        ('dudt', r'$\partial_t u$', -6),
        ('dvdt', r'$\partial_t v$', -10),
    ]:
        b.add_output('out_' + name, label, (11, y))
    for name, _, _, inputs in operations:
        b.add_edges([(source, name) for source in inputs])
    b.add_edges([
        ('add_pressure_rhs', 'out_dpdt'),
        ('neg_u', 'out_dudt'), ('neg_v', 'out_dvdt'),
    ])
    return b.build()
