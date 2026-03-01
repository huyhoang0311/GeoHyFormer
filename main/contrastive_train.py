import argparse
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from load_data import GHPDataset
from contrastive_model import GHP, NTXentLoss
from utils import evaluate
import os
import os.path as osp
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import numpy as np

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=str, default='./data', help='Path to dataset')
    p.add_argument('--name', type=str, required=True, help='Dataset name')
    p.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    p.add_argument('--batch_size', type=int, default=128, help='Batch size')
    p.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
    p.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay for optimizer')
    p.add_argument('--d_model', type=int, default=128, help='Model dimension')
    p.add_argument('--num_layers', type=int, default=3, help='Number of transformer layers')
    p.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    p.add_argument('--proj_dim', type=int, default=128, help='Projection head dimension')
    p.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    
    # Contrastive learning arguments
    p.add_argument('--use_contrastive', action='store_true', default=True, 
                   help='Use contrastive learning')
    p.add_argument('--contrastive_weight', type=float, default=0.5, 
                   help='Weight for contrastive loss (0-1)')
    p.add_argument('--temperature', type=float, default=0.07, 
                   help='Temperature for NT-Xent loss')
    p.add_argument('--aug_noise', type=float, default=0.1, 
                   help='Noise level for augmentation')
    
    # Resuming arguments
    p.add_argument('--resume', type=str, default=None, 
                   help='Path to checkpoint to resume from')
    p.add_argument('--seed', type=int, default=42, 
                   help='Random seed')
    
    return p.parse_args()

def set_seed(seed):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def create_augmented_view(embeddings, noise_level=0.1):
    """
    Create augmented embeddings by adding Gaussian noise
    """
    noise = torch.randn_like(embeddings) * noise_level
    return embeddings + noise

def train_one_epoch(model, train_loader, optimizer, criterion, contrastive_loss, 
                   device, use_contrastive=True, contrastive_weight=0.5, aug_noise=0.1):
    """
    Train for one epoch with optional contrastive learning
    """
    model.train()
    total_loss = 0.0
    total_cls_loss = 0.0
    total_cont_loss = 0.0
    total = 0
    y_true = []
    y_pred = []
    
    for batch_idx, data in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()
        
        # Forward pass with embedding return
        logits, embeddings, projected_embeddings = model(data, return_embedding=True)
        
        # Classification loss
        cls_loss = criterion(logits, data.y.view(-1))
        
        # Contrastive loss (supervised NT-Xent)
        if use_contrastive and contrastive_loss is not None:
            # Create augmented embeddings (view 1: original, view 2: with noise)
            projected_embeddings_aug = create_augmented_view(projected_embeddings, aug_noise)
            
            # Supervised contrastive loss using class labels
            cont_loss = contrastive_loss(projected_embeddings, projected_embeddings_aug, 
                                        labels=data.y.view(-1))
            
            # Combine losses: weighted sum
            loss = (1.0 - contrastive_weight) * cls_loss + contrastive_weight * cont_loss
            
            total_cls_loss += cls_loss.item() * data.y.size(0)
            total_cont_loss += cont_loss.item() * data.y.size(0)
        else:
            loss = cls_loss
            total_cls_loss += cls_loss.item() * data.y.size(0)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        batch_n = data.y.view(-1).size(0)
        total_loss += loss.item() * batch_n
        total += batch_n
        
        preds = logits.argmax(dim=-1)
        y_pred.extend(preds.cpu().detach().tolist())
        y_true.extend(data.y.view(-1).cpu().detach().tolist())
    
    # Calculate training metrics
    train_loss = total_loss / total if total > 0 else 0.0
    train_cls_loss = total_cls_loss / total if total > 0 else 0.0
    train_cont_loss = total_cont_loss / total if total > 0 else 0.0
    
    train_acc = accuracy_score(y_true, y_pred) if len(y_true) > 0 else 0.0
    train_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0) if len(y_true) > 0 else 0.0
    
    metrics = {
        'loss': train_loss,
        'cls_loss': train_cls_loss,
        'cont_loss': train_cont_loss,
        'acc': train_acc,
        'f1_macro': train_f1
    }
    return metrics

def evaluate_model(model, data_loader, device):
    """
    Evaluate model on validation or test set
    """
    model.eval()
    y_true = []
    y_pred = []
    y_pred_proba = []
    total_loss = 0.0
    total = 0
    
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for data in data_loader:
            data = data.to(device)
            logits = model(data)
            
            loss = criterion(logits, data.y.view(-1))
            batch_n = data.y.view(-1).size(0)
            total_loss += loss.item() * batch_n
            total += batch_n
            
            preds = logits.argmax(dim=-1)
            proba = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            
            y_pred.extend(preds.cpu().tolist())
            y_true.extend(data.y.view(-1).cpu().tolist())
            y_pred_proba.extend(proba.tolist())
    
    eval_loss = total_loss / total if total > 0 else 0.0
    acc = accuracy_score(y_true, y_pred) if len(y_true) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0) if len(y_true) > 0 else 0.0
    
    # Try computing AUC if binary classification
    try:
        auc = roc_auc_score(y_true, y_pred_proba)
    except:
        auc = 0.0
    
    metrics = {
        'loss': eval_loss,
        'acc': acc,
        'f1_macro': f1,
        'auc': auc
    }
    return metrics

def main():
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    print(f"\n=== Loading Dataset: {args.name} ===")
    ds = GHPDataset(root=args.root, name=args.name)
    
    train_idx = getattr(ds, 'train_idx', None)
    val_idx = getattr(ds, 'val_idx', None)
    test_idx = getattr(ds, 'test_idx', None)
    
    if train_idx is None or val_idx is None or test_idx is None:
        raise ValueError("Dataset must have train_idx, val_idx, and test_idx attributes")
    
    train_loader = DataLoader(ds[train_idx.tolist()], batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(ds[val_idx.tolist()], batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(ds[test_idx.tolist()], batch_size=args.batch_size, shuffle=False)
    
    print(f"Train set size: {len(train_idx)}")
    print(f"Val set size:   {len(val_idx)}")
    print(f"Test set size:  {len(test_idx)}")
    
    # Model
    print(f"\n=== Building Model ===")
    in_dim = ds.num_node_features
    model = GHP(
        in_dim=in_dim,
        d_model=args.d_model,
        num_layers=args.num_layers,
        n_heads=args.num_heads,
        proj_dim=args.proj_dim,
        dropout=args.dropout,
        num_classes=ds.num_classes if hasattr(ds, 'num_classes') else 2
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer and loss functions
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    contrastive_loss = NTXentLoss(temperature=args.temperature) if args.use_contrastive else None
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Resume from checkpoint if provided
    start_epoch = 1
    if args.resume is not None and os.path.exists(args.resume):
        print(f"\nResuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        start_epoch = checkpoint.get('epoch', 1) + 1
        print(f"Resumed from epoch {start_epoch - 1}")
    
    # Save directory
    save_dir = osp.join(args.root, args.name, 'processed')
    os.makedirs(save_dir, exist_ok=True)
    save_path = osp.join(save_dir, 'GHP_contrastive_best.pt')
    log_path = osp.join(save_dir, 'training_log.txt')
    
    # Training
    print(f"\n=== Training Configuration ===")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Use contrastive: {args.use_contrastive}")
    if args.use_contrastive:
        print(f"Contrastive weight: {args.contrastive_weight}")
        print(f"Temperature: {args.temperature}")
        print(f"Augmentation noise: {args.aug_noise}")
    print()
    
    best_val_acc = 0.0
    best_test_acc = 0.0
    best_val_f1 = 0.0
    best_test_f1 = 0.0
    patience = 10
    patience_counter = 0
    
    with open(log_path, 'w') as log_file:
        log_file.write("Epoch\tTrain Loss\tTrain Acc\tVal Loss\tVal Acc\tVal F1\tTest Acc\tTest F1\n")
        
        for epoch in range(start_epoch, args.epochs + 1):
            # Training
            train_metrics = train_one_epoch(
                model, train_loader, optimizer, criterion, contrastive_loss,
                device, args.use_contrastive, args.contrastive_weight, args.aug_noise
            )
            
            # Validation
            val_metrics = evaluate_model(model, val_loader, device)
            
            # Test
            test_metrics = evaluate_model(model, test_loader, device)
            
            # Learning rate scheduler step
            scheduler.step()
            
            # Print metrics
            print(f"Epoch {epoch:3d} | "
                  f"Train Loss {train_metrics['loss']:.4f} | "
                  f"Train Acc {train_metrics['acc']:.4f} | "
                  f"Val Loss {val_metrics['loss']:.4f} | "
                  f"Val Acc {val_metrics['acc']:.4f} | "
                  f"Val F1 {val_metrics['f1_macro']:.4f} | "
                  f"Test Acc {test_metrics['acc']:.4f} | "
                  f"Test F1 {test_metrics['f1_macro']:.4f}")
            
            # Log to file
            log_file.write(f"{epoch}\t{train_metrics['loss']:.4f}\t{train_metrics['acc']:.4f}\t"
                          f"{val_metrics['loss']:.4f}\t{val_metrics['acc']:.4f}\t"
                          f"{val_metrics['f1_macro']:.4f}\t{test_metrics['acc']:.4f}\t"
                          f"{test_metrics['f1_macro']:.4f}\n")
            log_file.flush()
            
            # Save best model
            is_best = (val_metrics['acc'] > best_val_acc) or \
                     (val_metrics['acc'] == best_val_acc and val_metrics['f1_macro'] > best_val_f1)
            
            if is_best:
                best_val_acc = val_metrics['acc']
                best_val_f1 = val_metrics['f1_macro']
                best_test_acc = test_metrics['acc']
                best_test_f1 = test_metrics['f1_macro']
                patience_counter = 0
                
                torch.save({
                    'epoch': epoch,
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'args': vars(args),
                    'best_val_acc': best_val_acc,
                    'best_test_acc': best_test_acc
                }, save_path)
                print(f"  -> Best model saved!")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {epoch}")
                    break
    
    # Summary
    print(f"\n=== Training Summary ===")
    print(f"Best Val Accuracy: {best_val_acc:.4f}")
    print(f"Best Val F1:       {best_val_f1:.4f}")
    print(f"Test Acc at Best:  {best_test_acc:.4f}")
    print(f"Test F1 at Best:   {best_test_f1:.4f}")
    print(f"Best model saved to: {save_path}")
    print(f"Training log saved to: {log_path}")

if __name__ == "__main__":
    main()
