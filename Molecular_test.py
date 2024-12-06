from rdkit import Chem
import networkx as nx
import matplotlib.pyplot as plt

# SMILES 字符串，例如苯的 SMILES
smiles = ' CC(=O)Nc1ccc(O)cc1'

# 将 SMILES 转换为 RDKit 分子对象
mol = Chem.MolFromSmiles(smiles)

# 创建一个空的 NetworkX 图
G = nx.Graph()

# 添加节点：每个原子
for atom in mol.GetAtoms():
    G.add_node(atom.GetIdx(), label=atom.GetSymbol())

# 添加边：每条化学键，不对边命名
for bond in mol.GetBonds():
    G.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())

# 绘制图形
pos = nx.spring_layout(G)  # 采用spring layout布局
nx.draw(G, pos, with_labels=True, labels=nx.get_node_attributes(G, 'label'))

# 展示图形
plt.show()