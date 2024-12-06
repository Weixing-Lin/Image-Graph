import matplotlib.pyplot as plt
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

# 1. 使用 RDKit 将 SMILES 转换为分子对象并绘制分子结构图
smiles = "CC(=O)Nc1ccc(O)cc1"
mol = Chem.MolFromSmiles(smiles)

# 生成二维坐标信息（必要）
rdDepictor.Compute2DCoords(mol)

# RDKit 绘制分子结构图
mol_img = Draw.MolToImage(mol, size=(300, 300))

# 2. 将分子对象转换为图结构
G = nx.Graph()

# 添加节点（原子），每个节点的标签为原子符号
for atom in mol.GetAtoms():
    atom_idx = atom.GetIdx()
    atom_symbol = atom.GetSymbol()
    G.add_node(atom_idx, label=atom_symbol)

# 添加边（键），每条边的标签为键类型
for bond in mol.GetBonds():
    start_atom_idx = bond.GetBeginAtomIdx()
    end_atom_idx = bond.GetEndAtomIdx()
    bond_type = bond.GetBondType()
    G.add_edge(start_atom_idx, end_atom_idx, label=str(bond_type))

# 3. 使用 spring_layout 生成节点布局，尽量使每条边的长度相等
# 使用 spring_layout，可以通过设置 `k` 参数来控制边的长度
pos = nx.spring_layout(G, seed=42, k=0.5)  # seed 确保可重复性，k 控制弹簧的长度

# 4. 可视化分子图和图结构，尽量保持布局一致
plt.figure(figsize=(10, 5))

# 左边显示 RDKit 分子结构图
plt.subplot(1, 2, 1)
plt.imshow(mol_img)
plt.axis('off')
plt.title("Molecular Structure (RDKit)")

# 右边显示 NetworkX 图结构
plt.subplot(1, 2, 2)

# 设置节点和边的颜色
node_colors = 'skyblue'
edge_colors = 'black'
node_labels = {node: G.nodes[node]['label'] for node in G.nodes}

# 使用 NetworkX 绘图
nx.draw(
    G,
    pos,
    with_labels=True,
    labels=node_labels,
    node_color=node_colors,
    edge_color=edge_colors,
    node_size=1000,
    font_size=16,
    font_color='black',
    font_weight='bold'
)
plt.title(f"Molecular Graph of {smiles} (Equal Edge Lengths)")

plt.show()
