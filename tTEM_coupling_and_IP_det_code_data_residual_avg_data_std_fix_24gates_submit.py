#%% running the following cell runs the whole methodology and reproduces Figure 5c without google image in the background

import os
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"   # see issue #152
os.environ["CUDA_VISIBLE_DEVICES"]="0"
from numba import cuda
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
config = tf.compat.v1.ConfigProto()
config.gpu_options.allow_growth = True
sess = tf.compat.v1.Session(config=config)
import statsmodels.api as sm
import h5py
from scipy import interpolate
from sklearn.metrics import confusion_matrix
import matplotlib
import time
from datetime import datetime, timedelta
import math
# matplotlib.use('ps')



t = np.array([9.19000e-06,1.11900e-05,1.31900e-05,1.51900e-05,1.71900e-05,1.91900e-05,2.11900e-05,2.36900e-05,2.66900e-05,3.01900e-05,3.46900e-05,4.06900e-05,
     4.81900e-05,5.71900e-05,6.86900e-05,8.31900e-05,1.01690e-04,1.25190e-04,1.54190e-04,1.91190e-04,2.37690e-04,2.95690e-04,3.69190e-04,4.61690e-04,
     5.78190e-04,7.24690e-04,9.09190e-04])

autoencoder = tf.keras.models.load_model('Auto_Encoder_var_len_0.0039.h5')


path = './Tanzania_Kigaye_1017_Tx3_RAW_export.xyz'

fid = open(path, 'r')
sub_string_LM = '/Gates for channel 1'
line_LM = fid.readline()
count_LM = 0
while not sub_string_LM in line_LM:
    line_LM = fid.readline()
    count_LM += 1
timegates_LM = np.fromstring(line_LM[23:], dtype=np.float, sep=' ')

fid = open(path, 'r')
sub_string_HM = '/Gates for channel 2'
line_HM = fid.readline()
count_HM = 0
while not sub_string_HM in line_HM:
    line_HM = fid.readline()
    count_HM += 1
timegates_HM = np.fromstring(line_HM[23:-2], dtype=np.float, sep=' ')

fid = open(path, 'r')
sub_string_timestamp = '/       DATE'
line_timestamp = fid.readline()
count_timestamp = 0
while not sub_string_timestamp in line_timestamp:
    line_timestamp = fid.readline()
    count_timestamp += 1

col_timestamp = np.char.split(line_timestamp, sep=',').item()
col_timestamp2 = ' '.join(col_timestamp).split()
col_timestamp = col_timestamp2[1:]



RemoveInitialGatesHM=3
RemoveInitialGatesLM=5

backstep = 0 # for compatabilæity
min_gates_eval = 15
strict_first_Ngates = 5

fid = open(path, 'r')
A = np.loadtxt(fid, str, skiprows=count_timestamp+1, delimiter =",")
timegates_HM = timegates_HM[RemoveInitialGatesHM:]


loc_gate1_LM = np.where(np.char.compare_chararrays(col_timestamp,'DBDT_Ch1GT1', '==', True))[0][0]
loc_use_gate_LM = np.where(np.char.compare_chararrays(col_timestamp,'DBDT_INUSE_Ch1GT1', '==', True))[0][0]
gate_num_loc_LM = np.where(np.char.compare_chararrays(col_timestamp,'NUMGATES', '==', True))[0][0]
loc_std_LM = np.where(np.char.compare_chararrays(col_timestamp,'DBDT_STD_Ch1GT1', '==', True))[0][0]
loc_alt_tx_LM = np.where(np.char.compare_chararrays(col_timestamp,'TX_ALTITUDE', '==', True))[0][0]
loc_umtx_LM = np.where(np.char.compare_chararrays(col_timestamp,'UTMX', '==', True))[0][0]
loc_umty_LM = np.where(np.char.compare_chararrays(col_timestamp,'UTMY', '==', True))[0][0]

loc_gate1_HM = np.where(np.char.compare_chararrays(col_timestamp,'DBDT_Ch2GT1', '==', True))[0][0] - 1
loc_use_gate_HM = np.where(np.char.compare_chararrays(col_timestamp,'DBDT_INUSE_Ch2GT1', '==', True))[0][0] - 1
gate_num_loc_HM = np.where(np.char.compare_chararrays(col_timestamp,'NUMGATES', '==', True))[0][0]
loc_std_HM = np.where(np.char.compare_chararrays(col_timestamp,'DBDT_STD_Ch2GT1', '==', True))[0][0] - 1
loc_alt_tx = np.where(np.char.compare_chararrays(col_timestamp,'TX_ALTITUDE', '==', True))[0][0]
loc_umtx = np.where(np.char.compare_chararrays(col_timestamp,'UTMX', '==', True))[0][0]
loc_umty = np.where(np.char.compare_chararrays(col_timestamp,'UTMY', '==', True))[0][0]
loc_current = np.where(np.char.compare_chararrays(col_timestamp,'CURRENT', '==', True))[0][0]
loc_altitude = np.where(np.char.compare_chararrays(col_timestamp,'TX_ALTITUDE', '==', True))[0][0]
loc_line = np.where(np.char.compare_chararrays(col_timestamp,'LINE_NO', '==', True))[0][0]

loc_ch_no = np.where(np.char.compare_chararrays(col_timestamp,'CHANNEL_NO', '==', True))[0][0]
ch_no = np.array(A[:,loc_ch_no].T, np.int)

ch1_idx = ch_no == 1
ch2_idx = np.logical_not(ch1_idx)

no_gates_HM = timegates_HM.shape[0]
no_gates_LM = timegates_LM.shape[0]
line = np.array(A[ch2_idx,loc_line], np.int)

soundings_HM = np.array((A[ch2_idx,loc_gate1_HM+RemoveInitialGatesHM:loc_gate1_HM+RemoveInitialGatesHM+no_gates_HM].T), np.float32)
# plt.loglog(timegates_HM, abs(soundings_HM[:,1000]))

data_std_HM = np.array(A[ch2_idx,loc_std_HM+RemoveInitialGatesHM:loc_std_HM+RemoveInitialGatesHM+no_gates_HM].T, np.float32)
data_std_HM [data_std_HM == 9999] = 0.30

gate_in_use_HM = np.array(A[ch2_idx,loc_use_gate_HM+RemoveInitialGatesHM:loc_use_gate_HM+RemoveInitialGatesHM+no_gates_HM].T, np.int)
flag_HM = np.sum(gate_in_use_HM,0)
flag_HM = flag_HM / flag_HM.max()

umtx = np.array(A[ch2_idx,loc_umtx], np.float32)
umty = np.array(A[ch2_idx,loc_umty], np.float32)
L_HM=(soundings_HM/(1+data_std_HM))-soundings_HM;
U_HM=(soundings_HM*(1+data_std_HM))-soundings_HM; 
sym_HM = np.array([L_HM,U_HM])

timegates = timegates_HM
data_raw = soundings_HM
use  = gate_in_use_HM
data_std_raw = data_std_HM
gates = np.sum(use,0)

setting = 1 # set to 1 to remove lateral high frequency couplings in the data
setting2 = 1 # set to 1 to have lower confidence on curves when std is higher


N = 3
data = data_raw.copy()
data_std = data_std_raw.copy()
unique_lines = np.unique(line)

for line_no in unique_lines:
    line_idx = line == line_no
    data_line_raw = data[:,line_idx]
    data_std_raw_line = data_std[:,line_idx]
    data_line = data_line_raw.copy()
    data_std_line = data_std_raw_line.copy()
    for i in range(N,data_line.shape[1]-N):
        data_line[:,i]= np.mean(data_line_raw[:,i-N:i+N+1], axis=1)
        std_values = data_std_raw_line[:, i-N:i+N+1] * data_line_raw[:,i-N:i+N+1]
        variances = np.square(std_values)
        combined_variance = np.mean(variances, axis=1)
        combined_std = np.sqrt(combined_variance)
        data_std_line[:,i] = combined_std / abs(data_line[:,i])
    data[:,line_idx] = data_line
    data_std[:,line_idx] = data_std_line
    




data_std_mod = data_std.copy()
for i in range(0,data_std.shape[1]):
    indices = np.where(np.diff(np.sign(data[:,i])))[0]
    zci = indices[0] if indices.size > 0 else None
    if indices.size > 0 and data_std_mod[zci,i] > 0.20:
       data_std_mod[zci,i]=0.19
    
    if indices.size > 0 and data_std_mod[zci+1,i] > 0.20:
       data_std_mod[zci+1,i]=0.19
    

    

L=(data/(1+data_std))-data;
U=(data*(1+data_std))-data; 
sym = np.array([L,U])

index = np.arange(data.shape[1])
index2 = np.empty(data.shape)
for ii in range(data.shape[1]):
    index2[:,ii] = (ii) * np.ones([data.shape[0],])

use = use.astype(np.bool)

NN_pred = np.empty([24,data.shape[1]])
nf = np.empty(data.shape[1], dtype=int)


L=(data/(1+data_std))-data;
U=(data*(1+data_std))-data; 

sym = np.array([L,U])
threshold = data_std_mod < 0.20

data_nan = np.log10(abs(data)).copy()
data_mask = np.log10(abs(data)).copy()


# to get the actual gate values to find the data curves that has less than X gates below 20% std
nf_raw = np.empty(data.shape[1], dtype=int)
for i in range(data.shape[1]):
    first_nf = np.where(threshold[:,i] == False)[0]
    first_nf  = first_nf
    if first_nf.size == 0:
        first_nf = np.zeros(2)
        first_nf[:] = timegates_HM.shape[0]
    # elif first_nf[0] <= 18:
    #     first_nf[0] = 18
    elif first_nf[0] > timegates_HM.shape[0]:
        first_nf[0] = timegates_HM.shape[0]
    nf_raw[i] = int(first_nf[0])
    


# to get the minimum, maximum and intermediate gate values to use for evaluating the network.
for i in range(data.shape[1]):
    first_nf = np.where(threshold[:,i] == False)[0]
    first_nf  = first_nf
    if first_nf.size == 0:
        first_nf = np.zeros(2)
        first_nf[:] = timegates_HM.shape[0]
    elif first_nf[0] <= min_gates_eval:
        first_nf[0] = min_gates_eval 
    elif first_nf[0] > timegates_HM.shape[0]:
        first_nf[0] = timegates_HM.shape[0]
    nf[i] = int(first_nf[0])
    
   


vector = np.vectorize(np.int)
nf_smooth = np.round(sm.nonparametric.lowess(nf,index, frac = 15/data.shape[1], it=0))[:,1]
nf_smooth = vector(nf_smooth)
nf_smooth[nf_smooth >= 24] = 24

nf_smooth = nf_smooth - backstep

nf_eval = np.empty(data.shape[1], dtype=int)
nf_eval = nf_smooth.copy()



f = interpolate.interp1d(np.log10(timegates), np.log10(abs(data)), fill_value="extrapolate", kind = 'linear', axis=0)
data_new = f(np.log10(t[:-3]))
x_test =data_new.T
x_test_mask = x_test.copy()






x_test =data_new.T
x_test_mask = x_test.copy()
x_test_mask_nan = x_test.copy()
data_smooth_nan = np.log10(abs(data)).copy()
data_smooth_lin_nan = data.copy()

for i in range(data.shape[1]):
    x_test_mask[i,nf_eval[i]:] = 0.
    x_test_mask_nan[i,nf_eval[i]:] = np.nan
    data_smooth_nan[nf_smooth[i]:,i] = np.nan
    data_smooth_lin_nan[nf_smooth[i]:,i] = np.nan


data_new_decoded = autoencoder.predict(x_test_mask).squeeze()

for i in range(data.shape[1]):
    data_new_decoded[i,nf_eval[i]:] = np.nan

finv = interpolate.interp1d(np.log10(t[0:-3]), data_new_decoded, fill_value="extrapolate", kind = 'linear', axis=1)
NN_pred = finv(np.log10(timegates))


for i in range(data.shape[1]):
    NN_pred[i,nf_smooth[i]:] = np.nan

    
rel_thr = 2.5
rel_err = abs(((10**NN_pred.T - 10**data_smooth_nan)  / 10**data_smooth_nan))  * 100
rel_err_norm = (rel_err / 100) / data_std




rel_threshold = rel_err_norm < rel_thr
gate_count = np.empty(data.shape[1], dtype=int)
gates_eval = np.count_nonzero(~np.isnan(rel_err_norm),0)
for i in range(data.shape[1]):
    first_nf = np.where(rel_threshold[:gates_eval[i],i] == False)[0]
    if first_nf.size == 0 :#and first_nf2.size == 0:
        first_nf = gates_eval[i]
        gate_count[i] = int(first_nf)
    else:
        gate_count[i] = int(first_nf[0]) # for first n gates below threshold
        # gate_count[i] = int(gates_eval[i] - first_nf.size) # for all gates below threshold




rel_threshold2 = rel_err_norm <= rel_thr
gate_count2 = np.empty(data.shape[1], dtype=int)
for i in range(data.shape[1]):
    first_nf2 = np.where(rel_threshold2[:gates_eval[i],i] == False)[0]
    if first_nf2.size == 0 :#and first_nf2.size == 0:
        first_nf2 = gates_eval[i]
        gate_count2[i] = int(first_nf2)
    else:
        gate_count2[i] = int(first_nf2[0]) # for first n gates below threshold
        # gate_count2[i] = int(gates_eval[i] - first_nf2.size) # for all gates below threshold




rel_threshold3 = rel_err <= 5
gate_count3 = np.empty(data.shape[1], dtype=int)
for i in range(data.shape[1]):
    first_nf3 = np.where(rel_threshold3[:gates_eval[i],i] == False)[0]
    if first_nf3.size == 0 :#and first_nf2.size == 0:
        first_nf3 = gates_eval[i]
        gate_count3[i] = int(first_nf3)
    else:
        gate_count3[i] = int(first_nf3[0]) # for first n gates below threshold



gate_count [gate_count2 < strict_first_Ngates] = 0
# gate_count [gate_count3 < strict_first_Ngates] = 0


metric = gate_count / (gates_eval)

if setting == 1:
    for ii in range(5,metric.shape[0]-5):
        if metric[ii] != 0 and metric[ii] != 1:
            count_one = np.sum(metric[ii-5:ii]) + np.sum(metric[ii+1:ii+5+1])
            if count_one == 0:
                metric[ii] = 0
            elif count_one == 10:
                metric[ii] = 1
        

metric_smooth = sm.nonparametric.lowess(metric,index, frac = 15/data.shape[1], it=0)[:,1]
metric_smooth [metric_smooth > 1] = 1


# plt.plot(metric)
# plt.plot(metric_smooth)

gates_thres = gates < 5
mse_smooth_max = np.round(np.max(metric_smooth))
mse_smooth2_n = metric_smooth

thr = np.linspace(0,mse_smooth_max, 250)
tpr = np.empty(thr.shape[0])
tnr = np.empty(thr.shape[0])
for i in range(thr.shape[0]):
    f = thr[i]
    gates_NN = mse_smooth2_n.copy()
    gates_NN = gates_NN <= f
    conf = confusion_matrix(gates_thres, gates_NN)
    tpr[i] = conf[0,0] / (conf[0,0] + conf[0,1]) * 100
    tnr[i] = conf[1,1] / (conf[1,1] + conf[1,0]) * 100


diff = abs(tpr - tnr)
f_opt  = 0.90
# f_opt  = thr[np.argmin(diff)]
gates_NN = mse_smooth2_n.copy()
gates_NN = gates_NN <= f_opt
#post processing on the curves taken out by the network
use_NN = np.zeros(data.shape).astype(np.bool)
for ii in range(gates_NN.shape[0]):
    if gates_NN[ii] == True and mse_smooth2_n[ii] < f_opt*1:
        use_NN[:,ii] = False
    elif gates_NN[ii] == True and gate_count2[ii] < 10: #  and mse_smooth2_n[ii] < 0.5
        use_NN[0:gate_count2[ii],ii] = True
    elif gates_NN[ii] == True and gate_count2[ii] >= 10 and nf_raw[ii] > 9:
        use_NN[0:gate_count2[ii],ii] = True
    # elif gates_NN[ii] == False and gates_eval[ii] <= 13: # less than equal 12 gates
    #     use_NN[5:gates_eval[ii]+4,ii] = True
    else:
        use_NN[0:,ii] = True

if setting2 == 1:
    for ii in range(gates_NN.shape[0]):
        if gates_NN[ii] == False and nf_eval[ii] <= 13: # less than equal 6 gates
            use_NN[:,ii] = False
            use_NN[0:gates_eval[ii],ii] = True


use_NN_noIP = use_NN.copy()
use_NN_count = (use_NN.shape[0]-np.sum(use_NN, axis = 0)) / use_NN.shape[0]
use_NN_count [np.logical_and(use_NN_count > 0, use_NN_count < 1)] = 0.6



arr_HM2 = ' '.join(col_timestamp)

A_NN = A.copy()

t_IP2 = np.array([1.24900e-05, 1.44900e-05, 1.64900e-05, 1.84900e-05, 2.04900e-05,
              2.29900e-05, 2.59900e-05, 2.94900e-05, 3.39900e-05, 3.99900e-05,
              4.74900e-05, 5.64900e-05, 6.79900e-05, 8.24900e-05, 1.01000e-04,
              1.24500e-04, 1.53500e-04, 1.90500e-04, 2.37000e-04, 2.95000e-04,
              3.68500e-04, 4.61000e-04, 5.77500e-04, 7.24000e-04, 9.08500e-04])
t_IP = t_IP2[:-1]

autoencoder_IP = tf.keras.models.load_model('Auto_Encoder_6x32_SD_mape_log_24gates_LeakyRelu_3L_0.0120_0.0118.h5')

IP_eval = metric_smooth < 1 * f_opt
timegates_HM_IP = timegates_HM[1:-2]


soundings_HM_for_IP = data[1:-2,IP_eval]
soundings_HM_std_for_IP = data_std[1:-2,IP_eval]


dBdt_IP_field = soundings_HM_for_IP.copy()
dBdt_IP_field_std = soundings_HM_std_for_IP.copy()

dBdt_IP_field [dBdt_IP_field == 9999] = np.nan
dBdt_IP_field_std [dBdt_IP_field_std == 9999] = np.nan




L_LM=(dBdt_IP_field/(1+dBdt_IP_field_std))-dBdt_IP_field;
U_LM=(dBdt_IP_field*(1+dBdt_IP_field_std))-dBdt_IP_field; 
sym_IP = np.array([L_LM,U_LM])



st = time.time()
dBdt_IP_flag_field = dBdt_IP_field.copy()
dBdt_IP_flag_field[dBdt_IP_field >= 0] = 1
dBdt_IP_flag_field[dBdt_IP_field < 0] = -1





x_halfspace = np.log10(abs((dBdt_IP_field))).T






dBdt_IP_field_std_mod = dBdt_IP_field_std.copy()
for i in range(0,dBdt_IP_field_std.shape[1]):
    indices = np.where(np.diff(np.sign(dBdt_IP_field[:,i])))[0]
    zci = indices[0] if indices.size > 0 else None
    if indices.size > 0 and dBdt_IP_field_std_mod[zci,i] > 0.20:
       dBdt_IP_field_std_mod[zci,i]=0.19
    
    if indices.size > 0 and dBdt_IP_field_std_mod[zci+1,i] > 0.20:
       dBdt_IP_field_std_mod[zci+1,i]=0.19
    
    if indices.size > 0 and zci.size != 0 and (zci - 1) > 0 and dBdt_IP_field_std_mod[zci-1,i] > 0.20:
        dBdt_IP_field_std_mod[zci-1,i]=0.19
    
    if indices.size > 0 and zci.size != 0 and (zci + 2) < dBdt_IP_field.shape[0] and dBdt_IP_field_std_mod[zci+2,i] > 0.20:
        dBdt_IP_field_std_mod[zci+2,i]=0.19



threshold = (dBdt_IP_field_std_mod < 0.20).T
dBdt_IP_flag_field1 = dBdt_IP_flag_field.copy().T
nf_IP = np.empty(x_halfspace.shape[0])



t_st = time.time()


for i in range(x_halfspace.shape[0]):
    first_nf = np.where(threshold[i,:] == False)[0]
    if first_nf.size == 0:
        first_nf = np.zeros(2, dtype = int)
        first_nf[:] = t_IP.shape[0]
    elif first_nf[0] > t_IP.shape[0]:
        first_nf[0] = t_IP.shape[0]
    elif first_nf[0] < 8:
        first_nf[0] = 8.
    x_halfspace[i,first_nf[0]:] = 0.
    dBdt_IP_flag_field1[i,first_nf[0]:] = 0.
    nf_IP[i] = first_nf[0]

nf_IP2 = nf_IP.copy()
# nf_IP2[nf_IP > 19] = 19
# x_test = x_halfspace
# x_test_flag = dBdt_IP_flag_field
# idx = 50
# plt.loglog(timegates_HM_IP, abs(dBdt_IP_field[:,idx]))
# plt.loglog(timegates_HM_IP, 10**x_halfspace[idx,:])







x_test = dBdt_IP_flag_field1
x_test[x_test == 0] = np.nan
x_test_dif = np.diff(x_test)
x_test_dif_ = np.where(np.isnan(x_test_dif), 0, x_test_dif)
x_test_dif_s = np.sum(abs(x_test_dif_),1) <= 2 # one sign change
x_test_dif_n_p = np.sum(x_test_dif_ == 2,1) == 0 # no negative to positive transition
x_test_dif_t =np.logical_and(x_test_dif_s, x_test_dif_n_p) # curves with one sign change and no negative to positive transition


x_test_ = x_halfspace[x_test_dif_t,:]
x_test_dif_ = x_test_dif_[x_test_dif_t,:]
x_test_dif__  = np.append(x_test_dif_, np.zeros((x_test_dif_.shape[0],1)), axis=1) # Insert values before column 3

shifted = np.zeros(x_test_dif__.shape, dtype=x_test_dif__.dtype)
shifted[:, 1:] = x_test_dif__[:, :-1]


x_test_ [x_test_dif__ != 0] = 0.
x_test_ [shifted != 0] = 0.

# plt.loglog(t, abs(dBdt_IP_field[:,idx]))
# plt.loglog(t, 10**x_halfspace[idx,:])'
# plt.loglog(timegates_HM_IP, 10**x_test_[0,:])



decoded_imgs1_test = autoencoder_IP.predict(x_test_[:,0:24]).squeeze()

# #%%
# idxx = 10
# plt.loglog(t_IP, 10**x_test_[idxx,0:24])
# plt.loglog(t_IP, 10**decoded_imgs1_test[idxx,0:24])

#  for raw1
soundings_HM_for_IP_raw = data_raw[1:-2,IP_eval]
soundings_HM_std_for_IP_raw = data_std_raw[1:-2,IP_eval]
dBdt_IP_field_raw = soundings_HM_for_IP_raw.copy()
dBdt_IP_field_std_raw = soundings_HM_std_for_IP_raw.copy()
dBdt_IP_field_raw [dBdt_IP_field_raw == 9999] = np.nan
dBdt_IP_field_std_raw [dBdt_IP_field_std_raw == 9999] = np.nan
dBdt_IP_flag_field_raw = dBdt_IP_field_raw.copy()
dBdt_IP_flag_field_raw[dBdt_IP_field_raw >= 0] = 1
dBdt_IP_flag_field_raw[dBdt_IP_field_raw < 0] = -1

x_halfspace_raw = np.log10(abs((dBdt_IP_field_raw))).T



dBdt_IP_field_std_mod_raw = dBdt_IP_field_std_raw.copy()
for i in range(0,dBdt_IP_field_std_raw.shape[1]):
    indices = np.where(np.diff(np.sign(dBdt_IP_field_raw[:,i])))[0]
    zci = indices[0] if indices.size > 0 else None
    if indices.size > 0 and dBdt_IP_field_std_mod_raw[zci,i] > 0.20:
       dBdt_IP_field_std_mod_raw[zci,i]=0.19
    
    if indices.size > 0 and dBdt_IP_field_std_mod_raw[zci+1,i] > 0.20:
       dBdt_IP_field_std_mod_raw[zci+1,i]=0.19
    
    if indices.size > 0 and zci.size != 0 and (zci - 1) > 0 and dBdt_IP_field_std_mod_raw[zci-1,i] > 0.20:
        dBdt_IP_field_std_mod_raw[zci-1,i]=0.19
    
    if indices.size > 0 and zci.size != 0 and (zci + 2) < dBdt_IP_field_raw.shape[0] and dBdt_IP_field_std_mod_raw[zci+2,i] > 0.20:
        dBdt_IP_field_std_mod_raw[zci+2,i]=0.19
        
threshold_raw = (dBdt_IP_field_std_mod_raw < 0.20).T
dBdt_IP_flag_field1_raw = dBdt_IP_flag_field_raw.copy().T
nf_IP_raw = np.empty(x_halfspace_raw.shape[0])

for i in range(x_halfspace_raw.shape[0]):
    first_nf = np.where(threshold_raw[i,:] == False)[0]
    if first_nf.size == 0:
        first_nf = np.zeros(2, dtype = int)
        first_nf[:] = t_IP.shape[0]
    elif first_nf[0] > t_IP.shape[0]:
        first_nf[0] = t_IP.shape[0]
    elif first_nf[0] < 8:
        first_nf[0] = 8.
    x_halfspace_raw[i,first_nf[0]:] = 0.
    dBdt_IP_flag_field1_raw[i,first_nf[0]:] = 0.
    nf_IP_raw[i] = first_nf[0]

x_test_raw = dBdt_IP_flag_field1_raw
x_test_raw[x_test_raw == 0] = np.nan
x_test_dif_raw = np.diff(x_test_raw)
x_test_dif__raw = np.where(np.isnan(x_test_dif_raw), 0, x_test_dif_raw)
x_test_dif_s_raw = np.sum(abs(x_test_dif__raw),1) <= 2 # one sign change
x_test_dif_n_p_raw = np.sum(x_test_dif__raw == 2,1) == 0 # no negative to positive transition
x_test_dif_t_raw =np.logical_and(x_test_dif_s_raw, x_test_dif_n_p_raw) # curves with one sign change and no negative to positive transition
x_test__raw = x_halfspace_raw[x_test_dif_t_raw,:]
x_test_dif__raw = x_test_dif__raw[x_test_dif_t_raw,:]
x_test_dif___raw  = np.append(x_test_dif__raw, np.zeros((x_test_dif__raw.shape[0],1)), axis=1) # Insert values before column 3
shifted_raw = np.zeros(x_test_dif___raw.shape, dtype=x_test_dif___raw.dtype)
shifted_raw[:, 1:] = x_test_dif___raw[:, :-1]
x_test__raw [x_test_dif___raw != 0] = 0.
x_test__raw [shifted_raw != 0] = 0.


decoded_imgs1_test_raw = autoencoder_IP.predict(x_test__raw[:,0:24]).squeeze()

# plt.loglog(t_IP, 10**x_test__raw[idxx,0:24])
# plt.loglog(t_IP, 10**decoded_imgs1_test_raw[idxx,0:24])

x_test2_raw = 10**x_test__raw[:,0:24]
x_test2_raw[x_test__raw[:,0:24] == 0] = np.nan

de_test2_raw = (10**decoded_imgs1_test_raw)
de_test2_raw[x_test__raw[:,0:24] == 0] = np.nan

rel_err_test_raw = (de_test2_raw - x_test2_raw) / (x_test2_raw) * 100


x_orig_raw = dBdt_IP_field_raw[:,x_test_dif_t_raw].copy().T # for display original curves in below code
x_orig_std_raw=dBdt_IP_field_std_raw[:,x_test_dif_t_raw].copy().T # for display original curves in below code
x_mod_std_raw = x_orig_std_raw.copy()

for i in range(0,x_orig_std_raw.shape[0]): #increase the std of zero crossing for rel error calculation
    indices = np.where(np.diff(np.sign(x_orig_raw[i,:])))[0]
    zci = indices[0] if indices.size > 0 else None
    if indices.size > 0 and x_mod_std_raw[i,zci] < 0.50:
       x_mod_std_raw[i,zci]=0.50
    if indices.size > 0 and x_mod_std_raw[i,zci+1] < 0.50:
       x_mod_std_raw[i,zci+1]=0.50
    if indices.size > 0 and zci.size != 0 and (zci - 1) > 0 and x_mod_std_raw[i,zci-1] < 0.20:
       x_mod_std_raw[i,zci-1]=0.20
    if indices.size > 0 and zci.size != 0 and (zci + 2) < x_orig_raw.shape[1] and x_mod_std_raw[i,zci+2] < 0.20:
       x_mod_std_raw[i,zci+2]=0.20



rel_err_norm_test_raw = ((rel_err_test_raw/100) / x_mod_std_raw[:,0:24])

gates_eval_IP_raw = np.sum(~np.isnan(x_test2_raw), axis = 1, dtype=int)
gate_count2_IP_raw = np.logical_and(~np.isnan(x_test2_raw), (abs(rel_err_norm_test_raw) < 2.5))
gate_count_IP_raw = np.sum(gate_count2_IP_raw, axis = 1, dtype=int)
metric_IP2_raw = gate_count_IP_raw / gates_eval_IP_raw

metric_IP2_raw [gates_eval_IP_raw < 10] = 0 

metric_IP__raw = np.zeros(x_test_dif_t_raw.shape)
metric_IP__raw[x_test_dif_t_raw] = metric_IP2_raw

metric_IP_raw = np.zeros(metric.shape)
metric_IP_raw[IP_eval] = metric_IP__raw
# plt.plot(metric_IP2)
metric_IP_smooth_raw = sm.nonparametric.lowess(metric_IP_raw,index, frac = 15/data.shape[1], it=0)[:,1]


decoded_IP__raw = np.zeros((x_test_dif_t_raw.shape[0], decoded_imgs1_test_raw.shape[1])) * np.nan
decoded_IP__raw[x_test_dif_t_raw,:] = decoded_imgs1_test_raw

decoded_IP_raw = np.zeros((metric.shape[0], decoded_imgs1_test_raw.shape[1])) * np.nan
decoded_IP_raw[IP_eval,:] = decoded_IP__raw


data_residual_IP2_raw = np.sqrt(np.nanmean(((np.log10(x_test2_raw) - np.log10(de_test2_raw))**2) / ((np.log10(1+x_mod_std_raw[:,0:24]))**2),1))
data_residual_IP__raw = np.zeros(x_test_dif_t_raw.shape) * np.nan
data_residual_IP__raw[x_test_dif_t_raw] = data_residual_IP2_raw


#Filter to not consider data that has no negatives in it
pos_eval_gates_raw = np.sum(dBdt_IP_flag_field1_raw>0,1)
IP_eval_all_pos_raw = pos_eval_gates_raw == nf_IP_raw

# det_IP[:,IP_eval_all_pos == True] = False
data_residual_IP__raw[IP_eval_all_pos_raw == True] = np.nan



data_residual_IP_raw = np.zeros(metric.shape) * np.nan
data_residual_IP_raw[IP_eval] = data_residual_IP__raw

data_fit_thres_raw = 1
det_IP_raw = np.full(use_NN.shape, False, dtype = bool)
det_IP_raw[:,data_residual_IP_raw < data_fit_thres_raw] = True




#
x_test2 = 10**x_test_[:,0:24]
x_test2[x_test_[:,0:24] == 0] = np.nan

de_test2 = (10**decoded_imgs1_test)
de_test2[x_test_[:,0:24] == 0] = np.nan

rel_err_test = (de_test2 - x_test2) / (x_test2) * 100

total_t = (time.time() - t_st)*1e6
print(total_t/5131)


t_st = time.time()

x_orig = dBdt_IP_field[:,x_test_dif_t].copy().T # for display original curves in below code
x_orig_std=dBdt_IP_field_std[:,x_test_dif_t].copy().T # for display original curves in below code
x_mod_std = x_orig_std.copy()

for i in range(0,x_orig_std.shape[0]): #increase the std of zero crossing for rel error calculation
    indices = np.where(np.diff(np.sign(x_orig[i,:])))[0]
    zci = indices[0] if indices.size > 0 else None
    if indices.size > 0 and x_mod_std[i,zci] < 0.50:
       x_mod_std[i,zci]=0.50
    if indices.size > 0 and x_mod_std[i,zci+1] < 0.50:
       x_mod_std[i,zci+1]=0.50
    if indices.size > 0 and zci.size != 0 and (zci - 1) > 0 and x_mod_std[i,zci-1] < 0.20:
       x_mod_std[i,zci-1]=0.20
    if indices.size > 0 and zci.size != 0 and (zci + 2) < x_orig.shape[1] and x_mod_std[i,zci+2] < 0.20:
       x_mod_std[i,zci+2]=0.20



rel_err_norm_test = ((rel_err_test/100) / x_mod_std[:,0:24])

gates_eval_IP = np.sum(~np.isnan(x_test2), axis = 1, dtype=int)
gate_count2_IP = np.logical_and(~np.isnan(x_test2), (abs(rel_err_norm_test) < 2.5))
gate_count_IP = np.sum(gate_count2_IP, axis = 1, dtype=int)
metric_IP2 = gate_count_IP / gates_eval_IP

metric_IP2 [gates_eval_IP < 10] = 0 

metric_IP_ = np.zeros(x_test_dif_t.shape)
metric_IP_[x_test_dif_t] = metric_IP2

x_test_add = np.zeros((x_test_dif_t.shape[0], x_test_.shape[1]))
x_test_add[x_test_dif_t,:] = x_test_


metric_IP = np.zeros(metric.shape)
metric_IP[IP_eval] = metric_IP_

x_test_add_ = np.zeros((metric.shape[0], x_test_.shape[1]))
x_test_add_[IP_eval,:] = x_test_add



# plt.plot(metric_IP2)
metric_IP_smooth = sm.nonparametric.lowess(metric_IP,index, frac = 15/data.shape[1], it=0)[:,1]


decoded_IP_ = np.zeros((x_test_dif_t.shape[0], decoded_imgs1_test.shape[1])) * np.nan
decoded_IP_[x_test_dif_t,:] = decoded_imgs1_test

decoded_IP = np.zeros((metric.shape[0], decoded_imgs1_test.shape[1])) * np.nan
decoded_IP[IP_eval,:] = decoded_IP_


data_residual_IP2 = np.sqrt(np.nanmean(((np.log10(x_test2) - np.log10(de_test2))**2) / ((np.log10(1+x_mod_std[:,0:24]))**2),1))
data_residual_IP_ = np.zeros(x_test_dif_t.shape) * np.nan
data_residual_IP_[x_test_dif_t] = data_residual_IP2


#Filter to not consider data that has no negatives in it
pos_eval_gates = np.sum(dBdt_IP_flag_field1>0,1)
IP_eval_all_pos = pos_eval_gates == nf_IP

# det_IP[:,IP_eval_all_pos == True] = False
data_residual_IP_[IP_eval_all_pos == True] = np.nan # if curve is all pos?



data_residual_IP = np.zeros(metric.shape) * np.nan
data_residual_IP[IP_eval] = data_residual_IP_


data_fit_thres = 1

for i in range(3, len(data_residual_IP) - 3):
    if (
        (data_residual_IP[i] < data_fit_thres)
        and (data_residual_IP[i + 1] > data_fit_thres or np.isnan(data_residual_IP[i + 1]))
        and (data_residual_IP[i - 1] > data_fit_thres or np.isnan(data_residual_IP[i - 1]))
        and (data_residual_IP[i + 2] > data_fit_thres or np.isnan(data_residual_IP[i + 2]))
        and (data_residual_IP[i - 2] > data_fit_thres or np.isnan(data_residual_IP[i - 2]))
    ):
        data_residual_IP[i] = np.nan


det_IP = np.full(use_NN.shape, False, dtype = bool)
det_IP[:,data_residual_IP < data_fit_thres] = True

det_IP_save = np.sum(det_IP, 0)

det_IP_save[metric_smooth > 0.9] = 10

# plt.scatter(umtx, umty, marker = '.', c=det_IP_save, s=5, cmap = 'bwr')

use_NN_IP = use_NN_noIP.copy()

not_in_use_nn = np.zeros(x_orig.shape, dtype=bool)
thres = 1.5
for i in range(x_orig.shape[0]):
    first_nf = np.where(abs(rel_err_norm_test[i,:]) > thres)[0]
    if first_nf.size == 0 :#and first_nf2.size == 0:
        first_nf = gates_eval[i]
        gate_count[i] = int(first_nf)
        not_in_use_nn[i,gate_count[i]:] = True
    else:
        gate_count[i] = int(first_nf[0]) # for first n gates below threshold
        not_in_use_nn[i,gate_count[i]:] = True
        # gate_count[i] = int(gates_eval[i] - first_nf.size) # for all gates below threshold

inuse_nn = np.invert(not_in_use_nn).astype(int)

inuse_nn_2 = np.zeros(dBdt_IP_field.shape, dtype=bool)
inuse_nn_2[:,x_test_dif_t] = inuse_nn.T.copy()

inuse_nn_3 = np.zeros(data.shape, dtype=bool)
inuse_nn_3[1:-2,IP_eval] = inuse_nn_2.copy()

use_NN_IP = inuse_nn_3.copy()

use_NN_combined = np.logical_or(use_NN_noIP.astype(bool), use_NN_IP)

# Figure 5 without google image in the background
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

values = np.unique(det_IP_save)
norm = Normalize(vmin=values.min(), vmax=values.max())
cmap = plt.get_cmap('bwr')

plt.scatter(
    umtx,
    umty,
    marker='.',
    c=det_IP_save,
    s=5,
    cmap=cmap,
    norm=norm
)

labels = {
    0:  'Not 1-D res/IP fittable',
    10: '1-D res. only fittable',
    27: '1-D IP fittable'
}

legend_handles = [
    Line2D(
        [0], [0],
        marker='o',
        linestyle='none',
        markerfacecolor=cmap(norm(value)),
        markeredgecolor='none',
        markersize=7,
        label=labels[value]
    )
    for value in values
]

plt.legend(handles=legend_handles, title='Classification')
plt.show()

#%% this cell generates fig 6
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D  # Import the Line2D for custom legend
font = 12

idx = 9127 #9127, 1270, 614 for fig 5

plt.figure(constrained_layout=True, figsize=(3, 6.2), num=str(idx))
# ax2 = plt.twinx()

# Find positions of positive and negative values
pos = data[1:, idx] > 0 
neg = data[1:, idx] < 0 

# Prepare the data for line collection
points = np.array([timegates_HM[1:], abs(data[1:, idx])]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)

# Create a list of colors based on the sign of the data
colors = ['C0' if val > 0 else 'C1' for val in data_raw[1:, idx]]

# Create a LineCollection from the segments
lc = LineCollection(segments, colors=colors, linewidths=1)

# Add the LineCollection to the current axes
plt.gca().add_collection(lc)

# Add error bars separately for positive and negative values
legend_elements = []  # List to hold the legend handles

for sign, color, label in zip((pos, neg), ('C0', 'C1'), ('Positive', 'Negative')):
    plt.errorbar(timegates_HM[1:][sign], abs(data[1:, idx][sign]), 
                 yerr=abs(sym[:, 1:, idx][:, sign]), 
                 fmt='none', ecolor=color, capsize=3, lw=1)
    # Create a proxy artist for the legend
    legend_elements.append(Line2D([0], [0], color=color, lw=4, label=label))


plt.errorbar(timegates_HM[1:][pos], abs(data[1:, idx][pos]),yerr=abs(sym[:, 1:, idx][:, pos]), color = 'C0',  capsize=3, lw=1, label = 'Positive')
plt.errorbar(timegates_HM[1:][neg], abs(data[1:, idx][neg]),yerr=abs(sym[:, 1:, idx][:, neg]), color = 'C1',  capsize=3, lw=1, label = 'Negative')

reconstruct = decoded_IP[idx,:].copy()
reconstruct[x_test_add_[idx,:] == 0] = np.nan


# plt.loglog(timegates_HM[1:], 10**NN_pred[idx,1:].squeeze(), ':o', markerfacecolor='none', label='Output')
# plt.loglog(timegates_HM[1:], 10**NN_pred[idx,1:].squeeze(), ':.', color = 'C2', markerfacecolor='none', label='Output (Res-only Network)')

rel_err_rec = (10**reconstruct - abs(data[1:-2, idx])) / (abs(data[1:-2, idx]) ) * 100
rel_err_rec_norm = ((rel_err_rec/100) / data_std[1:-2,idx])
# rel_err_rec = (reconstruct - np.log10(abs(data[1:-2, idx]))) / np.log10(abs(data[1:-2, idx]) ) * 100
# rel_err_rec_norm = ((rel_err_rec/100) / (data_std[1:-2,idx]))


plt.loglog(timegates_HM[1:25], 10**reconstruct.squeeze(), '--.', color = 'k', markerfacecolor='none', label='Output', alpha = 0.5)
plt.plot(timegates_HM[1:25], 10**(reconstruct)*10000000,  ':.', color = 'C2', label = 'Error')
plt.plot(timegates_HM[1:25], 10**(reconstruct)*10000000,  '--', color = 'k', label = 'Threshold')



handles, labels = plt.gca().get_legend_handles_labels()
new_order = [3, 4, 0, 1, 2]  # just an example, replace with your desired order
handles = [handles[idx] for idx in new_order]
labels = [labels[idx] for idx in new_order]

plt.legend(handles, labels, loc='upper right')


# Set the scales to log
plt.xscale("log")
plt.yscale("log")
# plt.title('φ = 0.8')
# plt.title(r'$\mathit{φ} = 0.3 $')  # Italics in the title
plt.xlabel('Time (s)')
plt.ylabel('dB/dt (V/Am$^{2}$)')
plt.ylim([5e-13,4e-7]) # for 26
# plt.xlim([1e-5,1e-3])
plt.grid()
plt.gca().set_aspect("equal")


ax2 = plt.twinx()
# ax2.semilogx(timegates_HM[1:], abs(rel_err_norm[1:, idx]),  ':.', color = 'C2', label = 'Error')
ax2.semilogx(timegates_HM[1:25], abs(rel_err_rec_norm), ':.', color = 'C2', label = 'Error')
ax2.axhline(thres, linestyle = '--', linewidth = 1, color = 'k')
ax2.set_ylim([0, 10])
ax2.set_yticks([0, 1.5, 3, 4.5, 6, 7.5, 9])
ax2.set_ylabel('Reconstruction error (%)')

# data_fit = np.sqrt(np.nanmean(((np.log10(x_test2) - np.log10(de_test2))**2) / ((np.log10(1+x_mod_std[:,0:24]))**2),1))


plt.show()

idx = 1270 #9127, 1270, 614 for fig 5

plt.figure(constrained_layout=True, figsize=(3, 6.2), num=str(idx))
# ax2 = plt.twinx()

# Find positions of positive and negative values
pos = data[1:, idx] > 0 
neg = data[1:, idx] < 0 

# Prepare the data for line collection
points = np.array([timegates_HM[1:], abs(data[1:, idx])]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)

# Create a list of colors based on the sign of the data
colors = ['C0' if val > 0 else 'C1' for val in data_raw[1:, idx]]

# Create a LineCollection from the segments
lc = LineCollection(segments, colors=colors, linewidths=1)

# Add the LineCollection to the current axes
plt.gca().add_collection(lc)

# Add error bars separately for positive and negative values
legend_elements = []  # List to hold the legend handles

for sign, color, label in zip((pos, neg), ('C0', 'C1'), ('Positive', 'Negative')):
    plt.errorbar(timegates_HM[1:][sign], abs(data[1:, idx][sign]), 
                 yerr=abs(sym[:, 1:, idx][:, sign]), 
                 fmt='none', ecolor=color, capsize=3, lw=1)
    # Create a proxy artist for the legend
    legend_elements.append(Line2D([0], [0], color=color, lw=4, label=label))


plt.errorbar(timegates_HM[1:][pos], abs(data[1:, idx][pos]),yerr=abs(sym[:, 1:, idx][:, pos]), color = 'C0',  capsize=3, lw=1, label = 'Positive')
plt.errorbar(timegates_HM[1:][neg], abs(data[1:, idx][neg]),yerr=abs(sym[:, 1:, idx][:, neg]), color = 'C1',  capsize=3, lw=1, label = 'Negative')

reconstruct = decoded_IP[idx,:].copy()
reconstruct[x_test_add_[idx,:] == 0] = np.nan


# plt.loglog(timegates_HM[1:], 10**NN_pred[idx,1:].squeeze(), ':o', markerfacecolor='none', label='Output')
# plt.loglog(timegates_HM[1:], 10**NN_pred[idx,1:].squeeze(), ':.', color = 'C2', markerfacecolor='none', label='Output (Res-only Network)')

rel_err_rec = (10**reconstruct - abs(data[1:-2, idx])) / (abs(data[1:-2, idx]) ) * 100
rel_err_rec_norm = ((rel_err_rec/100) / data_std[1:-2,idx])
# rel_err_rec = (reconstruct - np.log10(abs(data[1:-2, idx]))) / np.log10(abs(data[1:-2, idx]) ) * 100
# rel_err_rec_norm = ((rel_err_rec/100) / (data_std[1:-2,idx]))


plt.loglog(timegates_HM[1:25], 10**reconstruct.squeeze(), '--.', color = 'k', markerfacecolor='none', label='Output', alpha = 0.5)
plt.plot(timegates_HM[1:25], 10**(reconstruct)*10000000,  ':.', color = 'C2', label = 'Error')
plt.plot(timegates_HM[1:25], 10**(reconstruct)*10000000,  '--', color = 'k', label = 'Threshold')



handles, labels = plt.gca().get_legend_handles_labels()
new_order = [3, 4, 0, 1, 2]  # just an example, replace with your desired order
handles = [handles[idx] for idx in new_order]
labels = [labels[idx] for idx in new_order]

plt.legend(handles, labels, loc='upper right')


# Set the scales to log
plt.xscale("log")
plt.yscale("log")
# plt.title('φ = 0.8')
# plt.title(r'$\mathit{φ} = 0.3 $')  # Italics in the title
plt.xlabel('Time (s)')
plt.ylabel('dB/dt (V/Am$^{2}$)')
plt.ylim([5e-13,4e-7]) # for 26
# plt.xlim([1e-5,1e-3])
plt.grid()
plt.gca().set_aspect("equal")


ax2 = plt.twinx()
# ax2.semilogx(timegates_HM[1:], abs(rel_err_norm[1:, idx]),  ':.', color = 'C2', label = 'Error')
ax2.semilogx(timegates_HM[1:25], abs(rel_err_rec_norm), ':.', color = 'C2', label = 'Error')
ax2.axhline(thres, linestyle = '--', linewidth = 1, color = 'k')
ax2.set_ylim([0, 10])
ax2.set_yticks([0, 1.5, 3, 4.5, 6, 7.5, 9])
ax2.set_ylabel('Reconstruction error (%)')

# data_fit = np.sqrt(np.nanmean(((np.log10(x_test2) - np.log10(de_test2))**2) / ((np.log10(1+x_mod_std[:,0:24]))**2),1))


plt.show()

idx = 618 #9127, 1270, 614 for fig 5

plt.figure(constrained_layout=True, figsize=(3, 6.2), num=str(idx))
# ax2 = plt.twinx()

# Find positions of positive and negative values
pos = data[1:, idx] > 0 
neg = data[1:, idx] < 0 

# Prepare the data for line collection
points = np.array([timegates_HM[1:], abs(data[1:, idx])]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)

# Create a list of colors based on the sign of the data
colors = ['C0' if val > 0 else 'C1' for val in data_raw[1:, idx]]

# Create a LineCollection from the segments
lc = LineCollection(segments, colors=colors, linewidths=1)

# Add the LineCollection to the current axes
plt.gca().add_collection(lc)

# Add error bars separately for positive and negative values
legend_elements = []  # List to hold the legend handles

for sign, color, label in zip((pos, neg), ('C0', 'C1'), ('Positive', 'Negative')):
    plt.errorbar(timegates_HM[1:][sign], abs(data[1:, idx][sign]), 
                 yerr=abs(sym[:, 1:, idx][:, sign]), 
                 fmt='none', ecolor=color, capsize=3, lw=1)
    # Create a proxy artist for the legend
    legend_elements.append(Line2D([0], [0], color=color, lw=4, label=label))


plt.errorbar(timegates_HM[1:][pos], abs(data[1:, idx][pos]),yerr=abs(sym[:, 1:, idx][:, pos]), color = 'C0',  capsize=3, lw=1, label = 'Positive')
plt.errorbar(timegates_HM[1:][neg], abs(data[1:, idx][neg]),yerr=abs(sym[:, 1:, idx][:, neg]), color = 'C1',  capsize=3, lw=1, label = 'Negative')

reconstruct = decoded_IP[idx,:].copy()
reconstruct[x_test_add_[idx,:] == 0] = np.nan


# plt.loglog(timegates_HM[1:], 10**NN_pred[idx,1:].squeeze(), ':o', markerfacecolor='none', label='Output')
# plt.loglog(timegates_HM[1:], 10**NN_pred[idx,1:].squeeze(), ':.', color = 'C2', markerfacecolor='none', label='Output (Res-only Network)')

rel_err_rec = (10**reconstruct - abs(data[1:-2, idx])) / (abs(data[1:-2, idx]) ) * 100
rel_err_rec_norm = ((rel_err_rec/100) / data_std[1:-2,idx])
# rel_err_rec = (reconstruct - np.log10(abs(data[1:-2, idx]))) / np.log10(abs(data[1:-2, idx]) ) * 100
# rel_err_rec_norm = ((rel_err_rec/100) / (data_std[1:-2,idx]))


plt.loglog(timegates_HM[1:25], 10**reconstruct.squeeze(), '--.', color = 'k', markerfacecolor='none', label='Output', alpha = 0.5)
plt.plot(timegates_HM[1:25], 10**(reconstruct)*10000000,  ':.', color = 'C2', label = 'Error')
plt.plot(timegates_HM[1:25], 10**(reconstruct)*10000000,  '--', color = 'k', label = 'Threshold')



handles, labels = plt.gca().get_legend_handles_labels()
new_order = [3, 4, 0, 1, 2]  # just an example, replace with your desired order
handles = [handles[idx] for idx in new_order]
labels = [labels[idx] for idx in new_order]

plt.legend(handles, labels, loc='upper right')


# Set the scales to log
plt.xscale("log")
plt.yscale("log")
# plt.title('φ = 0.8')
# plt.title(r'$\mathit{φ} = 0.3 $')  # Italics in the title
plt.xlabel('Time (s)')
plt.ylabel('dB/dt (V/Am$^{2}$)')
plt.ylim([5e-13,4e-7]) # for 26
# plt.xlim([1e-5,1e-3])
plt.grid()
plt.gca().set_aspect("equal")


ax2 = plt.twinx()
# ax2.semilogx(timegates_HM[1:], abs(rel_err_norm[1:, idx]),  ':.', color = 'C2', label = 'Error')
ax2.semilogx(timegates_HM[1:25], abs(rel_err_rec_norm), ':.', color = 'C2', label = 'Error')
ax2.axhline(thres, linestyle = '--', linewidth = 1, color = 'k')
ax2.set_ylim([0, 10])
ax2.set_yticks([0, 1.5, 3, 4.5, 6, 7.5, 9])
ax2.set_ylabel('Reconstruction error (%)')

# data_fit = np.sqrt(np.nanmean(((np.log10(x_test2) - np.log10(de_test2))**2) / ((np.log10(1+x_mod_std[:,0:24]))**2),1))


plt.show()

#%% Figure 7 line view 
line_for_data = line == 170
data_line = data[1:,line_for_data].T
data_line_std = data_std[1:,line_for_data].T
data_line_use_NN = use_NN_combined[1:,line_for_data].T
L_line=(data_line/(1+data_line_std))-data_line;
U_line=(data_line*(1+data_line_std))-data_line; 
sym_line = np.array([L_line,U_line])

umtx_line = umtx[line_for_data]
umty_line = umty[line_for_data]
differences_x = np.diff(umtx_line)
differences_y = np.diff(umty_line)
distances = np.sqrt(differences_x**2 + differences_y**2)
line_dist = np.insert(np.cumsum(distances), 0, 0)


reconst_line = decoded_IP[line_for_data,:]
x_test_add_line = x_test_add_[line_for_data,:]


fig, ax = plt.subplots(figsize = (10,5))    
index = np.arange(data_line.shape[0])
index2 = np.empty(data_line.shape)
for ii in range(data_line.shape[0]):
    index2[ii,:] = np.ones([data_line.shape[1],]) * line_dist[ii]

dis = data_line_use_NN == 0
pos = data_line >= 0
neg = data_line < 0
pos[dis == True] = False
neg[dis == True] = False

# for i in range(dBdt_ip.shape[0]):
    
ax.errorbar(index2[pos], abs(data_line[pos]), yerr=abs(sym_line[:,pos]), capsize=2, color='C0', elinewidth = 0.5,capthick = 0.5,
            linewidth = 1, alpha = 1, fmt='.', markersize=1, label = 'Positive')
ax.errorbar(index2[neg], abs(data_line[neg]), yerr=abs(sym_line[:,neg]), capsize=2, color='C1', elinewidth = 0.5,capthick = 0.5,
            linewidth = 1, alpha = 1, fmt='.', markersize=1, label = 'Negative')
ax.errorbar(index2[dis], abs(data_line[dis]), yerr=abs(sym_line[:,dis]), capsize=2, color='#999999', elinewidth = 1,capthick = 1,
            linewidth = 1, alpha = 1, fmt='.', markersize=1, label = 'Disabled')


ax.plot(line_dist, abs(data_line),color = 'k', linewidth = 0.5, alpha = 0.6)
# # plt.plot(index, abs(neg),color = 'C1', linewidth = 1)
ax.set_yscale('log')
ax.set_xlim([-5, data_line.shape[0]+5])

ax.axvline(line_dist[125], linewidth = 1, linestyle = '--', color = 'k')
ax.axvline(line_dist[230], linewidth = 1, linestyle = '--', color = 'k')
ax.axvline(line_dist[450], linewidth = 1, linestyle = '--', color = 'k')


ax.set_ylim([1e-12, 1e-6])
ax.set_ylabel('dB/dt (V/Am$^{2}$)')
ax.set_xlabel('Profile coordinate (m)')
lines, labels = ax.get_legend_handles_labels()
ax.legend(lines[:3], ['Positive', 'Negative', 'Disabled'], loc = 'upper left', ncol=3);

