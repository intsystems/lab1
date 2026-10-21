"""
Building a computational graph for the system of equations
acoustic_scattering_maze (The Well).

System:
    dp/dt + K * (du/dx + dv/dy) = 0
    du/dt + (1/rho) * dp/dx     = 0
    dv/dt + (1/rho) * dp/dy     = 0

Hence:
    dp/dt = -K * (du/dx + dv/dy)
    du/dt = -(1/rho) * dp/dx
    dv/dt = -(1/rho) * dp/dy

The nodes d/dt_p, d/dt_u, d/dt_v are removed: time derivatives
are the OUTPUT of the graph (out_dpdt, out_dudt, out_dvdt), not an operation
applied to variables inside the system.
"""

import networkx as nx
from graph_builder import GraphBuilder, visualize_graph


def build_acoustic_scattering_maze_graph() -> nx.DiGraph:
    """Builds the computational graph for acoustic_scattering_maze."""
    b = GraphBuilder()

    # ------------------------------------------------------------------
    # 1. Inputs: variables
    # ------------------------------------------------------------------
    b.add_variable('p', label='$p$', pos=(0, 2))
    b.add_variable('u', label='$u$', pos=(0, 0))
    b.add_variable('v', label='$v$', pos=(0, -2))

    # ------------------------------------------------------------------
    # 2. Inputs: parameters
    # ------------------------------------------------------------------
    b.add_parameter('K',   label='$K$',      pos=(0, 4))
    b.add_parameter('rho', label=r'$\rho$',  pos=(0, -4))

    # ------------------------------------------------------------------
    # 3. Spatial differentiation operations
    # ------------------------------------------------------------------
    b.add_operation('d_dx_p', label=r'$\partial/\partial x$', pos=(1, 3))
    b.add_operation('d_dy_p', label=r'$\partial/\partial y$', pos=(1, 1))
    b.add_operation('d_dx_u', label=r'$\partial/\partial x$', pos=(1, -1))
    b.add_operation('d_dy_v', label=r'$\partial/\partial y$', pos=(1, -3))

    # ------------------------------------------------------------------
    # 4. Arithmetic operations
    # ------------------------------------------------------------------
    # Equation 1: dp/dt = -K * (du/dx + dv/dy)
    b.add_operation('add_1', label='$+$',           pos=(2, -2))
    b.add_operation('mul_1', label=r'$\times$',     pos=(3, 2))
    b.add_operation('neg_1', label='$-$',           pos=(4, 2))

    # Equation 2: du/dt = -(1/rho) * dp/dx
    b.add_operation('inv_rho_1', label='$1/x$',     pos=(2, -1))
    b.add_operation('mul_2',     label=r'$\times$', pos=(3, 1))
    b.add_operation('neg_2',     label='$-$',       pos=(4, 1))

    # Equation 3: dv/dt = -(1/rho) * dp/dy
    b.add_operation('inv_rho_2', label='$1/x$',     pos=(2, -3))
    b.add_operation('mul_3',     label=r'$\times$', pos=(3, -1))
    b.add_operation('neg_3',     label='$-$',       pos=(4, -1))

    # ------------------------------------------------------------------
    # 5. Output nodes (time derivatives)
    # ------------------------------------------------------------------
    b.add_output('out_dpdt', label=r'$\partial p/\partial t$', pos=(5, 2))
    b.add_output('out_dudt', label=r'$\partial u/\partial t$', pos=(5, 1))
    b.add_output('out_dvdt', label=r'$\partial v/\partial t$', pos=(5, -1))

    # ------------------------------------------------------------------
    # 6. Edges
    # ------------------------------------------------------------------
    b.add_edges([
        # Spatial derivatives
        ('p', 'd_dx_p'), ('p', 'd_dy_p'),
        ('u', 'd_dx_u'),
        ('v', 'd_dy_v'),

        # Equation 1: dp/dt = -K * (du/dx + dv/dy)
        ('d_dx_u', 'add_1'),
        ('d_dy_v', 'add_1'),
        ('K',      'mul_1'),
        ('add_1',  'mul_1'),
        ('mul_1',  'neg_1'),
        ('neg_1',  'out_dpdt'),

        # Equation 2: du/dt = -(1/rho) * dp/dx
        ('rho',       'inv_rho_1'),
        ('inv_rho_1', 'mul_2'),
        ('d_dx_p',    'mul_2'),
        ('mul_2',     'neg_2'),
        ('neg_2',     'out_dudt'),

        # Equation 3: dv/dt = -(1/rho) * dp/dy
        ('rho',       'inv_rho_2'),
        ('inv_rho_2', 'mul_3'),
        ('d_dy_p',    'mul_3'),
        ('mul_3',     'neg_3'),
        ('neg_3',     'out_dvdt'),
    ])

    return b.build()


if __name__ == "__main__":
    G = build_acoustic_scattering_maze_graph()

    # Statistics
    print("Graph acoustic_scattering_maze:")
    print(f"  Nodes: {G.number_of_nodes()}")
    print(f"  Edges: {G.number_of_edges()}")
    print(f"  DAG:   {nx.is_directed_acyclic_graph(G)}")

    # List of nodes by type
    for t in ('variable', 'parameter', 'op', 'output'):
        names = [n for n, d in G.nodes(data=True) if d.get('type') == t]
        print(f"  {t}: {names}")

    # Visualization
    visualize_graph(
        G,
        title='Computational graph: acoustic_scattering_maze',
    )
    import matplotlib.pyplot as plt
    plt.show()
