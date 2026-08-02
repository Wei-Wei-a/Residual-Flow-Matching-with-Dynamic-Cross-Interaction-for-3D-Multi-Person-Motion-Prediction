import torch
from torch.utils.data import DataLoader, ConcatDataset,TensorDataset
from src.baseline_3dpw_new_arch.lib.dataset.dataset_util import collate_batch, create_dataset,get_datasets_mine
            
def dataloader_for(dataset, config, **kwargs):
    return DataLoader(dataset,
                      batch_size=config['TRAIN']['batch_size'],
                      num_workers=config['TRAIN']['num_workers'],
                      collate_fn=collate_batch,
                      **kwargs)
    
def dataloader_for_mine(dataset, config, **kwargs):
    return DataLoader(dataset,
                      batch_size=config.batch_size,
                      num_workers=config.num_workers,
                      collate_fn=collate_batch,
                      **kwargs)
def collate_batch_mine(batch):
    """
    :param batch: list of samples, each sample is a tensor from TensorDataset
    :return: batched tensor
    """
    batch=torch.stack([sample[0] for sample in batch])
    padding_mask = torch.ones(batch.size(0), batch.size(1))
    return batch,None, padding_mask

def get_3dpw_dataloader(split,cfg,shuffle,batch_size=None):
    if split=="train":
        dataset_train = ConcatDataset(get_datasets_mine(['3dpw'], cfg))
        dataloader_train = dataloader_for_mine(dataset_train, cfg, shuffle=shuffle, pin_memory=True)
        return dataloader_train
    elif split=="test":
        in_F, out_F = cfg.t_his, cfg.t_pred
        dataset_test = create_dataset("3dpw",  split="test", track_size=(in_F+out_F), track_cutoff=in_F, segmented=True)
        dataloader_test = DataLoader(dataset_test, batch_size=cfg.batch_size if batch_size==None else batch_size, num_workers=cfg.num_workers, shuffle=shuffle, collate_fn=collate_batch)
        return dataloader_test
    elif split=="jrt":
        in_F, out_F = cfg.t_his, cfg.t_pred
        
        test_tensor_path = getattr(cfg, 'test_tensor_path', None)
        if not test_tensor_path:
            raise ValueError(
                "3DPW evaluation tensor is not configured; pass --test-tensor."
            )
        data=torch.load(test_tensor_path,map_location=cfg.device).float()
            
        data=data.reshape(data.shape[0],data.shape[1],in_F+out_F,-1,3)
        
        dataset_jrt = TensorDataset(data)
        dataloader_jrt = DataLoader(dataset_jrt, batch_size=cfg.batch_size if batch_size is None else batch_size, shuffle=shuffle,collate_fn=collate_batch_mine)
        return dataloader_jrt
    
