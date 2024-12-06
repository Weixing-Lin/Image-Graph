import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils import add_self_loops
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import os
from functools import partial
import torchvision.transforms as transforms
import torchvision
from PIL import Image, ImageFilter
import random
from torchvision.models import ResNet18_Weights
from model.swin_transformer import SwinTransformer
import timm

class GINConv(MessagePassing):
    """
    Extension of GIN aggregation to incorporate edge information by concatenation.
    Args:
        emb_dim (int): dimensionality of embeddings for nodes and edges.
        embed_input (bool): whether to embed input or not.

    See https://arxiv.org/abs/1810.00826
    """

    def __init__(self, emb_dim, aggr="add"):
        super(GINConv, self).__init__()
        # multi-layer perceptron
        self.mlp = torch.nn.Sequential(torch.nn.Linear(emb_dim, 2 * emb_dim), torch.nn.ReLU(),
                                       torch.nn.Linear(2 * emb_dim, emb_dim))
        self.edge_embedding1 = torch.nn.Embedding(5, emb_dim)
        self.edge_embedding2 = torch.nn.Embedding(3, emb_dim)

        torch.nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        torch.nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

        self.aggr = aggr

    def forward(self, x, edge_index, edge_attr):
        # add self loops in the edge space
        edge_index = add_self_loops(edge_index, num_nodes=x.size(0))

        if edge_attr != None:
            # add features corresponding to self-loop edges.
            self_loop_attr = torch.zeros(x.size(0), 2)
            self_loop_attr[:, 0] = 4  # bond type for self-loop edge
            self_loop_attr = self_loop_attr.to(edge_attr.device).to(edge_attr.dtype)
            edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)

            edge_embeddings = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(edge_attr[:, 1])
        else:
            edge_embeddings = torch.zeros((edge_index[0].shape[1], x.shape[-1])).to(x.device)

        return self.propagate(edge_index[0], x=x, edge_attr=edge_embeddings)

    def message(self, x_j, edge_attr):
        return x_j + edge_attr

    def update(self, aggr_out):
        return self.mlp(aggr_out)


class GIN(torch.nn.Module):
    """

    Args:
        num_layer (int): the number of GNN layers
        emb_dim (int): dimensionality of embeddings
        JK (str): last, concat, max or sum.
        max_pool_layer (int): the layer from which we use max pool rather than add pool for neighbor aggregation
        drop_ratio (float): dropout rate
        gnn_type: gin, gcn, graphsage, gat
    Output:
        node representations
    """

    def __init__(self, num_layer, emb_dim, drop_ratio=0, atom=True):
        super(GIN, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio

        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        if atom:
            self.x_embedding1 = torch.nn.Embedding(120, emb_dim)
            self.x_embedding2 = torch.nn.Embedding(3, emb_dim)

            torch.nn.init.xavier_uniform_(self.x_embedding1.weight.data)
            torch.nn.init.xavier_uniform_(self.x_embedding2.weight.data)
        else:
            self.embedding = nn.Embedding(908, emb_dim)

        self.atom = atom

        ###List of MLPs
        self.gnns = torch.nn.ModuleList()
        for layer in range(num_layer):
            self.gnns.append(GINConv(emb_dim))

        ###List of batchnorms
        self.batch_norms = torch.nn.ModuleList()
        for layer in range(num_layer):
            self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))

    # def forward(self, x, edge_index, edge_attr):
    def forward(self, *argv):
        if len(argv) == 3:
            x, edge_index, edge_attr = argv[0], argv[1], argv[2]
        elif len(argv) == 1:
            data = argv[0]
            x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        else:
            raise ValueError("unmatched number of arguments.")

        if self.atom:
            x = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])
        else:
            x = self.embedding(x)

        h_list = [x]
        for layer in range(self.num_layer):
            h = self.gnns[layer](h_list[layer], edge_index, edge_attr)
            h = self.batch_norms[layer](h)
            # h = F.dropout(F.relu(h), self.drop_ratio, training = self.training)
            if layer == self.num_layer - 1:
                # remove relu for the last layer
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)
            h_list.append(h)

        ### Different implementations of Jk-concat
        node_representation = h_list[-1]

        return node_representation


class MolEmbedding(torch.nn.Module):
    def __init__(self,
                 emb_dim=300,
                 num_gnn_layers=5,
                 dropout=0.0):
        super(MolEmbedding, self).__init__()

        self.gnn = GIN(num_layer=num_gnn_layers,
                       emb_dim=emb_dim,
                       drop_ratio=dropout,
                       atom=True)

        self.proj = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),  # projection
        )

        self.frag_pred = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),  # projection
            nn.Linear(emb_dim, 800)
        )

        self.tree_pred = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),  # projection
            nn.Linear(emb_dim, 3000)
        )

        self.pool = global_mean_pool

    def forward(self, x, edge_index, batch, edge_attr=None):
        x = self.gnn(x, edge_index, edge_attr)
        return self.proj(x)


class FragEmbedding(torch.nn.Module):
    def __init__(self,
                 emb_dim=300,
                 num_gnn_layers=5,
                 dropout=0.0):
        super(FragEmbedding, self).__init__()

        self.gnn = GIN(num_layer=num_gnn_layers,
                       emb_dim=emb_dim,
                       drop_ratio=dropout,
                       atom=False)

        self.proj = nn.Sequential(
            nn.Linear(emb_dim, emb_dim)
        )

    def forward(self, x, edge_index, edge_attr=None):
        x = self.gnn(x, edge_index, edge_attr)
        return self.proj(x)


class GaussianBlur(object):
    """Gaussian blur augmentation in SimCLR https://arxiv.org/abs/2002.05709"""

    def __init__(self, sigma=[.1, 2.]):
        self.sigma = sigma

    def __call__(self, x):
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
        return x


class Image_model(torch.nn.Module):
    def __init__(self,
                 emb_dim=300,
                 size=224,
                 device=torch.device("cuda:" + str(0))):
        super(Image_model, self).__init__()
        self.model = timm.create_model('swin_base_patch4_window7_224', pretrained=False, img_size=224,  # 输入图像尺寸
                        pretrained_strict=False,use_checkpoint=False)
        image_ckpt = "model/swin_base_patch4_window7_224_22kto1k.pth"
        image_ckpt = torch.load(image_ckpt, map_location='cpu')
        self.model.load_state_dict(image_ckpt['model'], strict=True)
        self.n_features = self.model.num_features
        self.model.head = nn.Identity()

        for param in self.model.parameters():
            param.requires_grad = False

        self.fc_hidden = nn.Linear(self.n_features, emb_dim)
        self.img_transformer = transforms.Compose([transforms.CenterCrop(size),
                                                   transforms.RandomApply([
                                                       transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
                                                   ], p=0.8),
                                                   transforms.RandomGrayscale(p=0.2),
                                                   transforms.RandomRotation(degrees=360),
                                                   transforms.RandomApply([GaussianBlur([.1, 2.])], p=0.5),
                                                   transforms.RandomHorizontalFlip(),
                                                   transforms.ToTensor()])
        self.img_transformer_no_aug = transforms.Compose([transforms.CenterCrop(size), transforms.ToTensor()])
        self.device = device

    def forward(self, images, is_aug=False):
        input_batch = []
        for image_path in images:
            image = Image.open(image_path).convert('RGB')
            if is_aug is False:
                image_tensor = self.img_transformer_no_aug(image)
            else:
                image_tensor = self.img_transformer(image)
            input_batch.append(image_tensor)
        input_batch = torch.stack(input_batch)
        input_batch = input_batch.to(self.device)
        output = self.model(input_batch)
        return self.fc_hidden(output)


from prepare_data_old import MoleculePretrainDataset, mol_frag_collate
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim import AdamW
from torch_scatter import scatter
from torch.nn import CrossEntropyLoss, L1Loss
from tqdm import tqdm
from info_nce import InfoNCE

import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predictive pretraining')
    parser.add_argument('--root', type=str, default='resnet_dataset',
                        help='root for preparing and loading pretraining data.')
    parser.add_argument('--device', type=int, default=0, help='gpu id.')
    parser.add_argument('--epoch', type=int, default=100, help='number of training epochs.')
    parser.add_argument('--batchsize', type=int, default=256, help='batch size.')
    parser.add_argument('--dim', type=int, default=300, help='number of hidden dimensions.')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate.')
    parser.add_argument('--mol_layers', type=int, default=5, help='number of mol gnn layers.')
    parser.add_argument('--frag_layers', type=int, default=2, help='number of frag gnn layers.')
    parser.add_argument('--alpha', type=float, default=0.6, help='weight hyperparameter.')
    parser.add_argument('--save_path', type=str, default='./resnet_dataset', help='path to save pretrained models.')
    parser.add_argument('--image_model', type=str, default="ResNet18",
                        help='e.g. ResNet18, ResNet34, LeViT, ResNetViT, ResNetViT_1')
    parser.add_argument('--imageSize', type=int, default=224, help='the height / width of the input image to network')
    args = parser.parse_args()

    dataset = MoleculePretrainDataset(root=args.root, image_path=os.path.join(args.root, "processed"))
    collate_fn_with_params = partial(mol_frag_collate, image_path=os.path.join(args.root, "processed"))
    loader = DataLoader(dataset, batch_size=args.batchsize, collate_fn=collate_fn_with_params, shuffle=True,
                        num_workers=2)

    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")

    prop = args.alpha

    mol_model = MolEmbedding(emb_dim=args.dim, num_gnn_layers=args.mol_layers)

    mol_model.to(device)

    frag_model = FragEmbedding(emb_dim=args.dim, num_gnn_layers=args.frag_layers)

    frag_model.to(device)

    image_model = Image_model(emb_dim=args.dim, size=args.imageSize, device=device)

    image_model.to(device)

    criterion_frag = L1Loss()
    criterion_tree = CrossEntropyLoss()
    criterion_contrastive = InfoNCE()
    optimizer1 = AdamW(list(mol_model.parameters()) + list(frag_model.parameters()),
                       lr=args.lr)
    optimizer2 = AdamW(list(image_model.parameters()),
                       lr=args.lr)
    scheduler1 = ReduceLROnPlateau(optimizer1,
                                   patience=5)
    scheduler2 = ReduceLROnPlateau(optimizer2,
                                   patience=5)

    for epoch in range(args.epoch):

        print("EPOCH ", epoch)

        mol_model.train()
        frag_model.train()
        image_model.train()
        cum_loss = 0

        for step, batch in enumerate(tqdm(loader, desc="Train")):
            batch = batch.to(device)

            atom_embedding = mol_model(batch.x, batch.edge_index, batch.node_batch, batch.edge_attr)

            atom_sum_embedding = scatter(atom_embedding, batch.map, dim=0, reduce="mean")

            mol_graph_embedding = scatter(atom_embedding, batch.node_batch, dim=0, reduce="mean")

            frag_embedding = frag_model(batch.frag.squeeze(), batch.frag_edge_index)

            frag_graph_embedding = scatter(frag_embedding, batch.frag_batch, dim=0, reduce="mean")

            org_image_embedding = image_model(batch.org_img_path, is_aug=False)

            frag_image_embedding = image_model(batch.frag_img_path, is_aug=True)

            loss = prop*(criterion_contrastive(mol_graph_embedding + org_image_embedding,frag_graph_embedding + frag_image_embedding)) + (1-prop)*(prop*criterion_contrastive(mol_graph_embedding, org_image_embedding) + (1-prop)*criterion_contrastive(frag_graph_embedding,frag_image_embedding))
            # loss =  criterion_contrastive(mol_graph_embedding, frag_graph_embedding)/3+criterion_contrastive(org_image_embedding,frag_image_embedding)/3+criterion_contrastive(mol_graph_embedding, org_image_embedding)/3

            # if step%20==0:
            #     print("mol-mol:",criterion_contrastive(mol_graph_embedding,org_image_embedding))
            #     print("frag-frag:",criterion_contrastive(frag_graph_embedding,frag_image_embedding))
            #     print("img-img:",criterion_contrastive(org_image_embedding,frag_image_embedding))
            #     print("graph-graph:",criterion_contrastive(mol_graph_embedding,frag_graph_embedding))

            optimizer1.zero_grad()
            optimizer2.zero_grad()
            loss.backward()
            optimizer1.step()
            optimizer2.step()

            cum_loss += float(loss.cpu().item())

        scheduler1.step(cum_loss)
        scheduler2.step(cum_loss)
        print("LOSS ", cum_loss / step)
        if epoch % 10 == 0 or epoch == args.epoch - 1:
            if args.save_path:
                save_path = args.save_path + '/GIN_Swin_{}.pth'.format(epoch, args.alpha * 10)
                torch.save({
                    'mol_gnn': mol_model.gnn.state_dict(),
                    'frag_gnn': frag_model.gnn.state_dict(),
                    'resnet': image_model.model.state_dict()
                }, save_path)

