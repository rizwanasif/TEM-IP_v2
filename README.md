## Environment setup

Create the Conda environment using the provided `IP_env.yml` file:

```bash
conda env create -f IP_env.yml
```

Activate the Conda environment:

```bash
conda activate IP_env
```

The code was developed using Python 3.8.8. All required software
dependencies and their respective versions are specified in the
provided `IP_env.yml` file.

## Included files

- **`IP_env.yml`**  
  Exported Conda environment file containing the software dependencies
  and their respective versions.

- **`Auto_Encoder_var_len_0.0039.h5`**  
  Autoencoder network trained using resistivity-only TEM data.

- **`Auto_Encoder_6x32_SD_mape_log_24gates_LeakyRelu_3L_0.0120_0.0118.h5`**  
  Autoencoder network trained using TEM data affected by induced
  polarization (IP).

- **`Tanzania_Kigaye_1017_Tx3_RAW_export.zip`**  
  Field survey data from Kigaye, Tanzania. Unzip the file to obtain
  the survey data in XYZ format.

- **`tTEM_coupling_and_IP_det_code_data_residual_avg_data_std_fix_24gates_submit.py`**  
  Python script used to process the field survey data, apply the
  trained networks, and generate the results presented in the paper.

## Reproducing the results

1. Create and activate the Conda environment as described above.
2. Extract the field survey data from
   `Tanzania_Kigaye_1017_Tx3_RAW_export.zip`.
3. Open the provided Python script
   (`tTEM_coupling_and_IP_det_code_data_residual_avg_data_std_fix_24gates_submit.py`).
4. Run the Python script sequentially, cell by cell, using the
   provided Conda environment.

Executing all cells reproduces Figures 5, 6, and 7 presented in
the manuscript.
