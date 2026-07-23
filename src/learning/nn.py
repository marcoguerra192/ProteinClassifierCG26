''' 
/* SHREC 2025
Marco Guerra

*/
'''

# NN models

import numpy as np

import torch
import torch.nn as nn

from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


# define this variable as None
# it will stay None unless modified by calls to set_test_loader
_test_loader = None


class SimpleNN(nn.Module):
    def __init__(self, input_dim, num_classes):
        
        super(SimpleNN, self).__init__()

        self.dr = nn.Dropout(p=.25) # dropout layer
        self.fc1 = nn.Linear(input_dim, 120) 
        self.relu = nn.ReLU()  # ReLU activation
        self.fc2 = nn.Linear(120, 100) 
        #self.fcE = nn.Linear(111, 111) 
        self.fc3 = nn.Linear(100,97) 
        self.fc4 = nn.Linear(97, num_classes)  # Output layer
        

    def forward(self, x):
        #x = self.dr(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dr(x)
        #x = self.fcE(x)
        #x = self.relu(x)
        #x = self.dr(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dr(x)
        x = self.fc3(x)
        x = self.relu(x)
        x = self.dr(x)
        x = self.fc4(x)  # No softmax, since CrossEntropyLoss applies it internally
        return x

class SimpleNNLarger(nn.Module):
    def __init__(self, input_dim, num_classes):
        
        super().__init__()

        self.classifier = nn.Sequential(
        nn.Dropout(p=.25), # dropout layer
        nn.Linear(input_dim, 250), 
        nn.ReLU(),  # ReLU activation
        nn.Dropout(p=.2),
        nn.Linear(250, 120), 
        nn.ReLU(),
        nn.Dropout(p=.2),
        nn.Linear(120,97),
        nn.ReLU(),
        nn.Dropout(p=.2),
        nn.Linear(97, num_classes)  # Output layer
        )
        

    def forward(self, x):
    
        return self.classifier(x)

class Autoencoder(nn.Module):
    def __init__(self, size : int = 75 , noise : float = 0.0):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(size, 50),
            nn.ReLU(),
            nn.Linear(50, 30),
            nn.ReLU(),
            nn.Linear(30, 15)  # bottleneck
        )
        self.decoder = nn.Sequential(
            nn.Linear(15, 30),
            nn.ReLU(),
            nn.Linear(30, 50),
            nn.ReLU(),
            nn.Linear(50, size)
        )

        self.noise = noise

    def forward(self, x):
        x = x + self.noise * torch.randn_like(x)
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat

    def encode(self,x):

        return self.encoder(x)



def train(N_epochs,model,criterion, optimizer, device, train_loader, val_loader, save_path, patience=25, use_wandb=False):

    best_loss = float('inf')
    counter = 0

    train_losses = []
    #true_tr_losses = []
    val_losses = []
    acc_epochs = []
    accuracies = []
    balanced_accuracies = []
    f1_scores = []

    # test set track
    if _test_loader is not None:
        test_accuracies = []
        test_bal_accuracies = []
        test_f1_scores = []

    for epoch in range(N_epochs):  # Train for up to N_epochs epochs

        running_train_loss = 0.0


        # Validation Loss
        
        model.eval()

        
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()

        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        if epoch < 10 or (epoch % 5 ==0): # check accuracy

            model.eval()  # Set model to evaluation mode
            batch_acc = []
            batch_bal_acc = []
            batch_f1_score = []
            
            acc_epochs.append(epoch)
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    outputs = model(X_batch)
                    predicted = torch.argmax(outputs, dim=1)  # Get class with highest probability
                    predicted = predicted.cpu().numpy()
                    batch_acc.append( accuracy_score(y_batch.cpu().numpy(), predicted ) )
                    batch_bal_acc.append( balanced_accuracy_score(y_batch.cpu().numpy(), predicted ) )
                    batch_f1_score.append( f1_score(y_batch.cpu().numpy(), predicted, average = 'macro' ) )
                    

            
            batch_acc = np.array(batch_acc)
            batch_bal_acc = np.array(batch_bal_acc)
            batch_f1_score = np.array(batch_f1_score)
            
            accuracies.append( np.mean(batch_acc) )
            balanced_accuracies.append( np.mean(batch_bal_acc ) )
            f1_scores.append( np.mean(batch_f1_score) )


            if _test_loader is not None:

                test_acc = []
                test_bal_acc= []
                test_f1 = []
                with torch.no_grad():
                    for X_t, y_t in _test_loader:

                        X_t, y_t = X_t.to(device), y_t.to(device)
                        outputs = model(X_t)
                        predicted = torch.argmax(outputs, dim=1)  # Get class with highest probability
                        predicted = predicted.cpu().numpy()
                        test_acc.append( accuracy_score(y_t.cpu().numpy(), predicted ) )
                        test_bal_acc.append( balanced_accuracy_score(y_t.cpu().numpy(), predicted ) )
                        test_f1.append( f1_score(y_t.cpu().numpy(), predicted, average='macro' ) )

                test_acc = np.array(test_acc)
                test_bal_acc = np.array(test_bal_acc)
                test_f1 = np.array(test_f1)
                
                test_accuracies.append( np.mean(test_acc) )
                test_bal_accuracies.append( np.mean(test_bal_acc) )
                test_f1_scores.append( np.mean(test_f1) )
        
        model.train()
        for X_batch, y_batch in train_loader:

            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item()

        avg_train_loss = running_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        

        # Log to wandb
        if use_wandb:
            log_dict = {
                "train_loss": avg_train_loss,
                "val_loss": val_loss,
                "epoch": epoch,
                "val_accuracy":accuracies[-1],
                "val_bal_acc":balanced_accuracies[-1],
                "val_f1":f1_scores[-1]
            }

            if  _test_loader is not None:
                
                log_dict["test_accuracy"] = test_accuracies[-1]
                log_dict["test_bal_accuracy"] = test_bal_accuracies[-1]
                log_dict["test_f1"] = test_f1_scores[-1]
                
            wandb.log(log_dict)
    
        # Early Stopping Check
        if val_loss < best_loss:
            best_loss = val_loss
            counter = 0  # Reset counter if validation loss improves
            torch.save(model.state_dict(), save_path)  # Save best model
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping triggered.")
                break  # Stop training

        print(f"Epoch {epoch+1}, Val Loss: {val_loss:.4f}, Val Acc: {accuracies[-1]:.4f}", flush=True)


def set_test_loader(loader):
    ''' This function receives a pytorch data loader for the test set
    and creates a local variable for it. If this function is called by the caller
    of "training", then training can keep track of the performance of the model 
    on the test set.
    '''

    global _test_loader

    _test_loader = loader

def train_best(n_epochs, model, criterion, optimizer, device,
               train_loader, val_loader, save_path, patience=25,
               logger=None, test_loader=None):
    """Train with early stopping on the validation loss.

    Metrics are evaluated every epoch for the first ten epochs and every fifth
    epoch thereafter.  If `logger` is given, its `log_epoch` method is called
    at each evaluated epoch with the current metrics.

    Returns the metrics from the LAST evaluated epoch, which is the quantity
    reported in the manuscript: the test metrics of the early-stopped model,
    not the maximum reached at any point during training.  Selecting the epoch
    by test performance would be a form of test-set selection and is
    deliberately not done here.

    `test_loader` may be passed explicitly; if omitted, the module-level loader
    set by `set_test_loader` is used, for compatibility with older call sites.
    """
    if test_loader is None:
        test_loader = _test_loader

    best_loss = float("inf")
    counter = 0
    latest = {}          # metrics from the most recent evaluated epoch

    def evaluate(loader):
        """Mean over batches of accuracy, balanced accuracy and macro F1.

        Metrics are averaged over batches rather than pooled over the whole
        set; this is preserved from the code used for the manuscript.  The
        test loader is constructed with a single full-size batch, so the two
        are identical for the reported test metrics.
        """
        accs, bals, f1s = [], [], []
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                pred = torch.argmax(model(x), dim=1).cpu().numpy()
                true = y.cpu().numpy()
                accs.append(accuracy_score(true, pred))
                bals.append(balanced_accuracy_score(true, pred))
                f1s.append(f1_score(true, pred, average="macro"))
        return float(np.mean(accs)), float(np.mean(bals)), float(np.mean(f1s))

    for epoch in range(n_epochs):

        # -- validation loss (every epoch; drives early stopping) -----------
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                val_loss += criterion(model(x), y).item()
        val_loss /= len(val_loader)

        # -- metrics (on the evaluation schedule) ---------------------------
        evaluated = epoch < 10 or epoch % 5 == 0
        if evaluated:
            val_acc, val_bal, val_f1 = evaluate(val_loader)
            latest = {
                "val_accuracy": val_acc,
                "val_bal_acc": val_bal,
                "val_f1": val_f1,
            }
            if test_loader is not None:
                test_acc, test_bal, test_f1 = evaluate(test_loader)
                latest.update({
                    "test_accuracy": test_acc,
                    "test_bal_accuracy": test_bal,
                    "test_f1": test_f1,
                })

        # -- training -------------------------------------------------------
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item()
        train_loss = running / len(train_loader)

        # -- logging (only on evaluated epochs, so the history is not padded
        #    with repeated values) --------------------------------------------
        if evaluated and logger is not None:
            logger.log_epoch(epoch, train_loss=train_loss, val_loss=val_loss,
                             **latest)

        # -- early stopping -------------------------------------------------
        if val_loss < best_loss:
            best_loss = val_loss
            counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            counter += 1
            if counter >= patience:
                print(f"    early stopping at epoch {epoch + 1}")
                break

        if evaluated:
            print(f"    epoch {epoch + 1}: val loss {val_loss:.4f}, "
                  f"val acc {latest['val_accuracy']:.4f}", flush=True)

    return latest
    

def predict(model, data_loader, device):

    model.eval()  # Set model to evaluation mode
    y_pred = []
    
    with torch.no_grad():  # No gradient calculation needed
        for batch_X, batch_y in data_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            predicted = torch.argmax(outputs, dim=1)  # Get class with highest probability
            y_pred.extend(predicted.cpu().numpy())

    return y_pred




