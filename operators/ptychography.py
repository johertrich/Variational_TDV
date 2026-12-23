import torch 
from deepinv.utils import patch_extractor
from deepinv.physics import Physics, NoiseModel, LinearPhysics
import numpy as np
from tqdm import tqdm

def get_Ptychography_operator(img_shape, num_probes=7, noise_alpha=20.0, device="cpu"):
    probe = torch.zeros((96, 96), device=device)

    probe_x = np.linspace(-1, 1, probe.shape[0])
    probe_y = np.linspace(-1, 1, probe.shape[1])
    xx, yy = np.meshgrid(probe_x, probe_y)
    probe[xx**2 + yy**2 <= 0.6] = 1.0


    distance_x = (img_shape[1] - probe.shape[-1]) // (num_probes - 1) 
    distance_y = (img_shape[0] - probe.shape[-1]) // (num_probes - 1) 

    probe_position_x = np.arange(0, num_probes) * distance_x
    probe_position_y = np.arange(0, num_probes) * distance_y
    xx, yy = np.meshgrid(probe_position_x, probe_position_y)
    probe_pos = np.stack([xx.ravel(), yy.ravel()])

    forward_op = Ptychography(probe_pos, probe, im_shape=[img_shape[0],img_shape[1]], noise_model=ShotNoise(noise_alpha))
    return forward_op

class ShotNoise(NoiseModel):
    def __init__(
            self,
            alpha,
            rng: torch.Generator | None = None,):

        super().__init__(rng=rng)
        self.alpha=alpha

    def forward(self, x):
        return (x**2 + self.alpha * x * torch.randn_like(x)).clamp(min=0.0, max=None).sqrt()

class Ptychography(Physics):
    def __init__(self, 
                 probe_positions, 
                 probe, 
                 im_shape, 
                 **kwargs):
        """
        probe_position: numpy array [2, num_probes] upper left coordinates of the probe positions
        probe: mxm matrix, representing the probe

        """
        super().__init__(**kwargs)

        self.probe_positions = probe_positions
        self.probe = probe

        self.im_shape = im_shape
        self.kwargs=kwargs

    def to_linear(self):
        return PtychographyLinear(self.probe_positions, self.probe, self.im_shape, **self.kwargs)

    def A(self, x):
        """
        x: nxn image
        
        """
        probe = self.probe.to(x.device).unsqueeze(0)

        linear_ind = self.probe_positions[0,:] + (x.shape[-1] - probe.shape[-1] + 1)  * self.probe_positions[1,:]
        linear_ind = torch.from_numpy(linear_ind).long()
        linear_ind = linear_ind.to(x.device)

        x_cmplx = x[:,:1]+1j*x[:,1:2]

        patches, linear_inds = patch_extractor(x_cmplx, n_patches=self.probe_positions.shape[-1],
                                        patch_size=self.probe.shape[-1],
                                        position_inds_linear=linear_ind)
        
        y = torch.abs(torch.fft.fft2(patches * probe))
        return y

    def compute_update_region(self):
        probe = self.probe.unsqueeze(0)

        linear_ind = self.probe_positions[0,:] + (self.im_shape[-1] - probe.shape[-1] + 1)  * self.probe_positions[1,:]
        linear_ind = torch.from_numpy(linear_ind).long().to(self.probe.device)

        x = torch.zeros([1,1,*self.im_shape]).to(self.probe.device)
        patches, linear_inds = patch_extractor(x, n_patches=self.probe_positions.shape[-1],
                                        patch_size=self.probe.shape[-1],
                                        position_inds_linear=linear_ind)
        patches = patches.squeeze()
        update_region = torch.zeros(self.im_shape).reshape(-1).to(x.device)
        update_region.index_put_(
                (linear_inds,), torch.repeat_interleave(probe, repeats=patches.shape[0], dim=0).view(-1), accumulate=True
            )
        update_region = update_region.reshape(self.im_shape)
        return update_region 

    def compute_overlap(self,num_probes_x=1):

        probe = self.probe.cpu().unsqueeze(0)

        linear_ind = self.probe_positions[0,:] + ( self.im_shape[-1] - probe.shape[-1] + 1)  * self.probe_positions[1,:]
        linear_ind = torch.from_numpy(linear_ind).long()
        
        ones = torch.ones((1,1, *self.im_shape))
        patches, linear_inds = patch_extractor(ones, n_patches=self.probe_positions.shape[-1],
                                        patch_size=self.probe.shape[-1],
                                        position_inds_linear=linear_ind)
        patches = patches.squeeze()
        
        probe1 = torch.zeros_like(ones).reshape(-1)
        probe1.index_put_(
                (linear_inds[0:np.prod(probe.shape)],), torch.repeat_interleave(torch.abs(probe), repeats=1, dim=0).view(-1), accumulate=True
            )
        probe1 = probe1.reshape(ones.shape)

        probe2 = torch.zeros_like(ones).reshape(-1)
        probe2.index_put_(
                (linear_inds[np.prod(probe.shape):2*np.prod(probe.shape)],), torch.repeat_interleave(torch.abs(probe), repeats=1, dim=0).view(-1), accumulate=True
            )
        probe2 = probe2.reshape(ones.shape)

        probe3 = torch.zeros_like(ones).reshape(-1)
        probe3.index_put_(
                (linear_inds[num_probes_x*np.prod(probe.shape):(num_probes_x+1)*np.prod(probe.shape)],), torch.repeat_interleave(torch.abs(probe), repeats=1, dim=0).view(-1), accumulate=True
            )
        probe3 = probe3.reshape(ones.shape)

        overlap_x = torch.sum( (probe1 * probe2) > 0) / torch.sum( (probe1 + probe2) > 0)
        overlap_y = torch.sum( (probe1 * probe3) > 0) / torch.sum( (probe1 + probe3) > 0)

        print("OVERLAP IN X: ", overlap_x.item()*100)
        print("OVERLAP IN Y: ", overlap_y.item()*100)


        return overlap_x.item()*100

    def simultaneous_pie(self, y, 
                            num_steps: int, 
                            update_region=None, 
                            calculate_loss: bool = False,
                            verbose: bool = True,
                            alpha: float = 0.0):

        x_init = torch.zeros((1, 1, *self.im_shape)) * torch.exp(1j*torch.zeros((1, 1, *self.im_shape)))
        x_init = x_init.to(y[0].device)

        probe = self.probe.to(x_init.device).unsqueeze(0)

        linear_ind = self.probe_positions[0,:] + (x_init.shape[-1] - probe.shape[-1] + 1)  * self.probe_positions[1,:]
        linear_ind = torch.from_numpy(linear_ind).long()
        linear_ind = linear_ind.to(x_init.device)

        patches, linear_inds = patch_extractor(x_init, n_patches=self.probe_positions.shape[-1],
                                        patch_size=self.probe.shape[-1],
                                        position_inds_linear=linear_ind)
        patches = patches.squeeze()

        scaling_factor = torch.zeros_like(x_init.real).view(-1) 
        scaling_factor.index_put_(
                (linear_inds,), torch.repeat_interleave(torch.abs(probe)**2, repeats=patches.shape[0], dim=0).view(-1), accumulate=True
            )
        scaling_factor = scaling_factor.reshape(x_init.shape)

        xk = x_init.clone()
        

        update_region_probe_full = (torch.abs(scaling_factor) > alpha)*1.0

        loss_ = [] 
        disable = not verbose
        for _ in tqdm(range(num_steps), disable=disable):

            patches, linear_inds = patch_extractor(xk, n_patches=self.probe_positions.shape[-1],
                                        patch_size=self.probe.shape[-1],
                                        position_inds_linear=linear_ind)
            patches = patches.squeeze()
            xk_fft = torch.fft.fft2(patches * probe)

            g_fft = y * torch.exp(1j * torch.angle(xk_fft))
            g_ifft = torch.fft.ifft2(g_fft) * torch.conj(probe)

            x_tmp = torch.zeros_like(xk).view(-1)
            x_tmp.index_put_(
                    (linear_inds,), g_ifft.view(-1), accumulate=True
                )
            x_tmp = x_tmp.reshape(xk.shape)

            x_tmp /= scaling_factor 
            x_tmp = x_tmp * update_region_probe_full
            torch.nan_to_num(x_tmp, out=xk)
           
            if update_region is not None:
                xk = xk * update_region.to(xk.device)


            if calculate_loss:
                y_sim, _ = self.forward(xk)
                loss_.append(torch.sum((y_sim - y)**2).item()/y.shape[0])

        if calculate_loss:
            return xk, loss_
        return xk

    def simultaneous_pie_pnp(self, y, 
                                num_steps: int,
                                sigma_w,  
                                denoiser,
                                x_init = None, 
                                update_region=None, 
                                calculate_loss=False, 
                                max_denoise=40, 
                                min_denoise=4,
                                lamb = 0.0007,
                                verbose=True):
        if x_init == None:
            x_init = torch.rand((1, 1, *self.im_shape)) * torch.exp(1j*torch.rand((1, 1, *self.im_shape)))
            x_init = x_init.to(y[0].device)

        probe = self.probe.to(x_init.device).unsqueeze(0)

        linear_ind = self.probe_positions[0,:] + (x_init.shape[-1] - probe.shape[-1] + 1)  * self.probe_positions[1,:]
        linear_ind = torch.from_numpy(linear_ind).long()
        linear_ind = linear_ind.to(x_init.device)

        patches, linear_inds = patch_extractor(x_init, n_patches=self.probe_positions.shape[-1],
                                        patch_size=self.probe.shape[-1],
                                        position_inds_linear=linear_ind)
        patches = patches.squeeze()

        scaling_factor = torch.zeros_like(x_init.real).view(-1) 
        scaling_factor.index_put_(
                (linear_inds,), torch.repeat_interleave(torch.abs(probe)**2, repeats=patches.shape[0], dim=0).view(-1), accumulate=True
            )
        scaling_factor = scaling_factor.reshape(x_init.shape)

        update_region_probe_full = (torch.abs(scaling_factor) > 0.0)*1.0

        x_init = x_init * update_region_probe_full.to(x_init.device)

        # find an enclosing rectangle for all ones 
        ones = np.argwhere(update_region_probe_full.squeeze().cpu().numpy() == 1)
        row_min, col_min = ones.min(axis=0)
        row_max, col_max = ones.max(axis=0)

        denoising_strength = np.exp(np.linspace(np.log(max_denoise/255.), np.log(min_denoise/255.), num_steps))

        muk = lamb/denoising_strength

        ck = 1 / (1 + muk*sigma_w.item()**2)
        xk = x_init.clone()

        loss_ = [] 
        disable = not verbose
        for i in tqdm(range(num_steps), disable=disable):

            patches, linear_inds = patch_extractor(xk, n_patches=self.probe_positions.shape[-1],
                                        patch_size=self.probe.shape[-1],
                                        position_inds_linear=linear_ind)
            patches = patches.squeeze()
            xk_fft = torch.fft.fft2(patches * probe) # F(P_l xk) = 

            
            g_fft = (ck[i] * y + (1 - ck[i]) * torch.abs(xk_fft) ) * torch.exp(1j * torch.angle(xk_fft)) 
            z_l = torch.fft.ifft2(g_fft) * torch.conj(probe)

            x_tmp = torch.zeros_like(xk).reshape(-1)
            x_tmp.index_put_(
                    (linear_inds,), z_l.view(-1), accumulate=True
                )
            x_tmp = x_tmp.reshape(xk.shape)

            xk[update_region_probe_full > 0] = x_tmp[update_region_probe_full > 0] / scaling_factor[update_region_probe_full > 0] # \tilde{z}_k
           
            ### denoise only the center 
            xk_abs =  torch.abs(xk)[:,:,row_min:row_max+1, col_min:col_max+1]
            xk_phase = torch.angle(xk)[:,:,row_min:row_max+1, col_min:col_max+1] # [-pi, pi]

            with torch.no_grad():
                xk_sub = denoiser(xk_abs * torch.exp(1j * xk_phase), denoising_strength[i]) 
            
            xk[:,:,row_min:row_max+1, col_min:col_max+1] = xk_sub #x_denoise_amp * torch.exp(1j*xk_phase)
            xk = xk * update_region_probe_full

            if calculate_loss:
                y_sim, _ = self.forward(xk)
                loss_.append(torch.sum((y_sim - y)**2).item()/y.shape[0])

        if calculate_loss:
            return xk, loss_
        return xk

    def simultaneous_pie_wcrr(self, y, 
                                reconstruct_method,
                                num_steps: int,
                                sigma_w,  
                                calculate_loss=False, 
                                max_denoise=40, 
                                min_denoise=4,
                                lamb = 0.0007,
                                x_init = None,
                                verbose=True,
                                sigma = None,
                                alpha: float = 0.0):
        if x_init is None:
            x_init = torch.rand((1, 1, *self.im_shape)) * torch.exp(1j*torch.rand((1, 1, *self.im_shape)))
        x_init = x_init.to(y[0].device)

        probe = self.probe.to(x_init.device).unsqueeze(0)

        linear_ind = self.probe_positions[0,:] + (x_init.shape[-1] - probe.shape[-1] + 1)  * self.probe_positions[1,:]
        linear_ind = torch.from_numpy(linear_ind).long()
        linear_ind = linear_ind.to(x_init.device)

        patches, linear_inds = patch_extractor(x_init, n_patches=self.probe_positions.shape[-1],
                                        patch_size=self.probe.shape[-1],
                                        position_inds_linear=linear_ind)
        patches = patches.squeeze()

        scaling_factor = torch.zeros_like(x_init.real).view(-1) 
        scaling_factor.index_put_(
                (linear_inds,), torch.repeat_interleave(torch.abs(probe)**2, repeats=patches.shape[0], dim=0).view(-1), accumulate=True
            )
        scaling_factor = scaling_factor.reshape(x_init.shape)

        update_region_probe_full = (torch.abs(scaling_factor) > alpha)*1.0

        x_init = x_init * update_region_probe_full.to(x_init.device)


        Dmat = torch.zeros_like(scaling_factor)
        Dmat[scaling_factor > alpha] = torch.sqrt(scaling_factor[scaling_factor > alpha]) 
        
        
        denoising_strength = np.exp(np.linspace(np.log(max_denoise/255), np.log(min_denoise/255), num_steps))

        muk = lamb/denoising_strength

        ck = 1 / (1 + muk*sigma_w.item()**2)
        xk = x_init.clone()
        loss_ = [] 
        
        A=lambda x: x*Dmat
        scale_physics=LinearPhysics(A=A, A_adjoint=A)
        
        disable = not verbose
        xk_last = torch.cat((xk.real,xk.imag),1)
        for i in tqdm(range(num_steps), disable=disable):

            patches, linear_inds = patch_extractor(xk, n_patches=self.probe_positions.shape[-1],
                                        patch_size=self.probe.shape[-1],
                                        position_inds_linear=linear_ind)
            patches = patches.squeeze()
            xk_fft = torch.fft.fft2(patches * probe) # F(P_l xk) = 

            
            g_fft = (ck[i] * y + (1 - ck[i]) * torch.abs(xk_fft) ) * torch.exp(1j * torch.angle(xk_fft)) # this computes rhs part of eqn 5, that is, solves equation (6)
            z_l_with_probe = torch.fft.ifft2(g_fft) * torch.conj(probe)
            x_tmp = torch.zeros_like(xk).reshape(-1)
            x_tmp.index_put_(
                    (linear_inds,), z_l_with_probe.view(-1), accumulate=True
                )
            x_tmp = x_tmp.reshape(xk.shape) # tgus us the accumulated sum of zkls
            x_tmp /= Dmat # D tilde z_k
            x_tmp[Dmat==0]=0.
                
            xk_real=torch.real(x_tmp)
            xk_imag=torch.imag(x_tmp)
            xk=torch.cat((xk_real,xk_imag),1)
            with torch.no_grad():
                x_recon = reconstruct_method(xk, scale_physics, denoising_strength[i], sigma, x_init = xk_last)              
            x_recon=x_recon[:,:1,:,:]+1j*x_recon[:,1:,:,:]
            xk=x_recon
            xk_last = torch.cat((xk.real,xk.imag),1)
            

            if calculate_loss:
                y_sim, _ = self.forward(xk)
                loss_.append(torch.sum((y_sim - y)**2).item()/y.shape[0])

        if calculate_loss:
            return xk, loss_
        return xk

class PtychographyLinear(LinearPhysics):
    def __init__(self, 
                probe_positions, 
                probe, 
                im_shape, 
                **kwargs):
        """
        probe_position: numpy array [2, num_probes] upper left coordinates of the probe positions
        probe: mxm matrix, representing the probe

        """
        super().__init__(**kwargs)

        self.probe_positions = probe_positions
        self.probe = probe

        self.im_shape = im_shape
        self.img_size = (2,im_shape[0],im_shape[1])
        self.scale = 1

    def A(self, x):
        """
        x: nxn image
        
        """
        probe = self.probe.to(x.device).unsqueeze(0)

        linear_ind = self.probe_positions[0,:] + (x.shape[-1] - probe.shape[-1] + 1)  * self.probe_positions[1,:]
        linear_ind = torch.from_numpy(linear_ind).long()
        linear_ind = linear_ind.to(x.device)

        x_cmplx = x[:,:1]+1j*x[:,1:2]

        patches, linear_inds = patch_extractor(x_cmplx, n_patches=self.probe_positions.shape[-1],
                                        patch_size=self.probe.shape[-1],
                                        position_inds_linear=linear_ind)
        
        y = torch.fft.fft2(patches * probe)
        return torch.stack((y.real, y.imag),1)/self.scale
