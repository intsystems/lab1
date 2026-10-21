"""Computational DAG for diagonal density tensor rho*diag(a, 1/a)."""
from graph_builder import GraphBuilder


def build_anisotropic_acoustic_graph():
    """Map fields and coefficients to the three time derivatives."""
    builder = GraphBuilder()
    for name, label, y in [('p', '$p$', -5), ('u', '$u$', 5), ('v', '$v$', 3)]:
        builder.add_variable(name, label, pos=(0, y))
    for name, label, y in [('K', '$K$', 7), ('rho', r'$\rho$', 1), ('a', '$a$', -3)]:
        builder.add_parameter(name, label, pos=(0, y))
    operations = [
        ('d_dx_p', r'$\partial/\partial x$', (1, -5)),
        ('d_dy_p', r'$\partial/\partial y$', (2, -7)),
        ('d_dx_u', r'$\partial/\partial x$', (1, 5)),
        ('d_dy_v', r'$\partial/\partial y$', (1, 3)),
        ('rho_x', r'$\times$', (1, 1)),
        ('inv_a', '$1/x$', (1, -3)),
        ('rho_y', r'$\times$', (2, -3)),
        ('inv_rho_x', '$1/x$', (2, 1)),
        ('inv_rho_y', '$1/x$', (3, -3)),
        ('divergence', '$+$', (2, 5)),
    ]
    for name, label, pos in operations:
        builder.add_operation(name, label, pos)
    for name, label, y in [('dpdt', r'$\partial_t p$', 5),
                            ('dudt', r'$\partial_t u$', -1),
                            ('dvdt', r'$\partial_t v$', -5)]:
        builder.add_operation(f'mul_{name}', r'$\times$', (4, y))
        builder.add_operation(f'neg_{name}', '$-$', (5, y))
        builder.add_output(f'out_{name}', label, (6, y))
        builder.add_edges([(f'mul_{name}', f'neg_{name}'), (f'neg_{name}', f'out_{name}')])
    builder.add_edges([
        ('p', 'd_dx_p'), ('p', 'd_dy_p'), ('u', 'd_dx_u'), ('v', 'd_dy_v'),
        ('rho', 'rho_x'), ('a', 'rho_x'), ('rho', 'rho_y'), ('a', 'inv_a'), ('inv_a', 'rho_y'),
        ('rho_x', 'inv_rho_x'), ('rho_y', 'inv_rho_y'),
        ('d_dx_u', 'divergence'), ('d_dy_v', 'divergence'),
        ('K', 'mul_dpdt'), ('divergence', 'mul_dpdt'),
        ('inv_rho_x', 'mul_dudt'), ('d_dx_p', 'mul_dudt'),
        ('inv_rho_y', 'mul_dvdt'), ('d_dy_p', 'mul_dvdt'),
    ])
    return builder.build()
