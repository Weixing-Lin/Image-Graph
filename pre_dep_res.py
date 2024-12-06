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
from PIL import Image,ImageFilter
import random
from torchvision.models import ResNet18_Weights

class MolEmbedding(torch.nn.Module):
    def __init__(self,
                 emb_dim=300,
                 num_gnn_layers=14,
                 dropout=0.0,
                 atom = True):
        super(MolEmbedding, self).__init__()

        self.gnn = load_DeeperGCN(num_layers=num_gnn_layers,
                                  hidden_channels=args.dim,
                                  dropout=dropout,
                                  atom=atom)
        graph_output = 0
        self.gnn.set_output_type(output=graph_output)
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

    def forward(self, x, edge_index, batch, edge_attr=None):
        x = self.gnn(x, edge_index,batch, edge_attr)
        return self.proj(x),self.frag_pred(x),self.tree_pred(x)

class GaussianBlur(object):
    """Gaussian blur augmentation in SimCLR https://arxiv.org/abs/2002.05709"""

    def __init__(self, sigma=[.1, 2.]):
        self.sigma = sigma

    def __call__(self, x):
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
        return x
def get_support_visual_model_names():
    return ["ResNet18", "ResNet34", "ResNet50", "ResNet101", "ResNet152"]

def load_image_model(modelname="ResNet18", emb_dim = 300):
    assert modelname in get_support_visual_model_names()
    if modelname == "ResNet18":
        model = torchvision.models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, emb_dim)
    if modelname == "ResNet34":
        model = torchvision.models.resnet34(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, emb_dim)
    if modelname == "ResNet50":
        model = torchvision.models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, emb_dim)
    if modelname == "ResNet101":
        model = torchvision.models.resnet101(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, emb_dim)
    if modelname == "ResNet152":
        model = torchvision.models.resnet152(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, emb_dim)
    return model

class Image_model(torch.nn.Module):
    def __init__(self,
                 emb_dim = 300,
                 modelname = "ResNet18",
                 size = 224,
                 device = torch.device("cuda:"+str(0))):
        super(Image_model,self).__init__()
        self.model = load_image_model(modelname=modelname,emb_dim=emb_dim)

        self.img_transformer = transforms.Compose([transforms.CenterCrop(size), transforms.ToTensor()])
        self.device = device


    def forward(self, images, is_aug = False):
        input_batch = []
        for image_path in images:
            image = Image.open(image_path)
            image_tensor = self.img_transformer(image)
            input_batch.append(image_tensor)
        input_batch = torch.stack(input_batch)
        input_batch = input_batch.to(self.device)
        output = self.model(input_batch)
        return output



from prepare_data_old import MoleculePretrainDataset, mol_frag_collate
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim import AdamW
from torch_scatter import scatter
from torch.nn import CrossEntropyLoss, L1Loss
from tqdm import tqdm
from info_nce import InfoNCE
from model.deeperGCN import load_DeeperGCN
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predictive pretraining')
    parser.add_argument('--root', type=str, default='Dataset_224', help='root for preparing and loading pretraining data.')
    parser.add_argument('--device', type=int, default=0, help='gpu id.')
    parser.add_argument('--epoch', type=int, default=100, help='number of training epochs.')
    parser.add_argument('--batchsize', type=int, default=256, help='batch size.')
    parser.add_argument('--num_layers', type=int, default=10, help='the num_layers of deepergcn')
    parser.add_argument('--dim', type=int, default=300, help='number of hidden dimensions.')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate.')
    parser.add_argument('--dropout', type=float, default=0.5, help='the dropout of deepergcn')
    parser.add_argument('--alpha', type=float, default=0.5, help='weight hyperparameter.')
    parser.add_argument('--save_path', type=str, default='./resnet_dataset', help='path to save pretrained models.')
    parser.add_argument('--image_model', type=str, default="ResNet18", help='e.g. ResNet18, ResNet34, LeViT, ResNetViT, ResNetViT_1')
    parser.add_argument('--weight_decay', default=-5, type=float, help='weight decay pow (default: -5)')
    parser.add_argument('--imageSize', type=int, default=224, help='the height / width of the input image to network')
    args = parser.parse_args()
    prop = 0.5
    print(123456,"fc")
    dataset = MoleculePretrainDataset(root=args.root)
    collate_fn_with_params  = partial(mol_frag_collate,image_path = os.path.join(args.root, "processed"))
    loader = DataLoader(dataset, batch_size=args.batchsize, collate_fn=collate_fn_with_params, shuffle=True,num_workers=2)

    device = torch.device("cuda:"+str(args.device)) if torch.cuda.is_available() else torch.device("cpu")

    image_model = Image_model(modelname=args.image_model,emb_dim=args.dim,size=args.imageSize,device = device)
    image_model.to(device)

    mol_model = MolEmbedding(num_gnn_layers=args.num_layers, emb_dim=args.dim, dropout=args.dropout)
    mol_model = mol_model.to(device)

    frag_model = MolEmbedding(num_gnn_layers=args.num_layers//2,emb_dim=args.dim, dropout=args.dropout,atom=False)
    frag_model = frag_model.to(device)

    criterion_frag = L1Loss()
    criterion_tree = CrossEntropyLoss()
    criterion_contrastive = InfoNCE()
    optimizer1 = torch.optim.Adam(filter(lambda x: x.requires_grad, image_model.parameters()), lr=args.lr,
                                  weight_decay=10 ** args.weight_decay)
    optimizer2 = torch.optim.Adam(filter(lambda x: x.requires_grad,
           list(frag_model.parameters()) + list(mol_model.parameters())), lr=args.lr,
                                  weight_decay=10 ** args.weight_decay)

    scheduler1 = ReduceLROnPlateau(optimizer1,
                                patience = 5)
    scheduler2 = ReduceLROnPlateau(optimizer2,
                                patience = 5)

    for epoch in range(args.epoch):

        print("EPOCH ", epoch)
        
        mol_model.train()
        frag_model.train()
        image_model.train()

        cum_loss = 0

        for step, batch in enumerate(tqdm(loader, desc="Train")):

            batch = batch.to(device)

            mol_graph_embedding, frag_pred, tree_pred = mol_model(batch.x, batch.edge_index, batch.node_batch, batch.edge_attr)

            # mol_graph_embedding = scatter(atom_embedding, batch.node_batch, dim=0, reduce="mean")

            frag_graph_embedding,_,_ = frag_model(batch.frag.squeeze(), batch.frag_edge_index,batch.frag_batch)

            # frag_graph_embedding = scatter(frag_embedding, batch.frag_batch, dim=0, reduce="mean")

            org_image_embedding = image_model(batch.aug_org_img_path)

            frag_image_embedding = image_model(batch.aug_frag_img_path)

            loss = (prop * (criterion_contrastive(mol_graph_embedding, frag_graph_embedding) + criterion_contrastive(
                mol_graph_embedding, org_image_embedding)
                            + (criterion_contrastive(org_image_embedding, frag_image_embedding)))
                    + (1 - prop) * (
                                criterion_frag(frag_pred, batch.frag_unique.reshape(frag_pred.shape)) + criterion_tree(
                            tree_pred, batch.tree)))

            optimizer1.zero_grad()
            optimizer2.zero_grad()
            loss.backward()
            optimizer1.step()
            optimizer2.step()

            cum_loss += float(loss.cpu().item())

        scheduler1.step(cum_loss)
        scheduler2.step(cum_loss)
        print("LOSS ", cum_loss/step)
        if epoch % 10 ==0 or epoch == args.epoch-1:
            if args.save_path:
                save_path = args.save_path +'/DeeperGCN_Resnet_fc{}.pth'.format(epoch,args.alpha*10)
                torch.save({
                    'mol_gnn':mol_model.state_dict(),
                    'frag_gnn':frag_model.state_dict(),
                    'resnet':image_model.state_dict()
                }, save_path)

