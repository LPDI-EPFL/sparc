#!/bin/bash
################## Sparc installation script
################## specify conda/mamba folder, and installation folder for git repositories, and whether to use mamba or $pkg_manager
# Default value for pkg_manager
pkg_manager='conda'
cuda=''
install_ligandmpnn=false
install_rfdaa=false
install_af3=false

# Define the short and long options
OPTIONS=p:c:lra
LONGOPTIONS=pkg_manager:,cuda:,install_LigandMPNN,install_RFDaa,install_AF3

# Parse the command-line options
PARSED=$(getopt --options=$OPTIONS --longoptions=$LONGOPTIONS --name "$0" -- "$@")
eval set -- "$PARSED"

# Process the command-line options
while true; do
  case "$1" in
    -p|--pkg_manager)
      pkg_manager="$2"
      shift 2
      ;;
    -c|--cuda)
      cuda="$2"
      shift 2
      ;;
    -l|--install_LigandMPNN)
      install_ligandmpnn=true
      shift
      ;;
    -r|--install_RFDaa)
      install_rfdaa=true
      shift
      ;;
    -a|--install_AF3)
      install_af3=true
      shift
      ;;
    --)
      shift
      break
      ;;
    *)
      echo -e "Invalid option $1" >&2
      exit 1
      ;;
  esac
done

# Example usage of the parsed variables
echo -e "Package manager: $pkg_manager"
echo -e "CUDA: $cuda"
echo -e "Install LigandMPNN: $install_ligandmpnn"
echo -e "Install RFDiffusionAllAtom: $install_rfdaa"
echo -e "Install AlphaFold3: $install_af3"

############################################################################################################
############################################################################################################
################## initialisation
SECONDS=0

# set paths needed for installation and check for conda installation
install_dir=$(pwd)
CONDA_BASE=$(conda info --base 2>/dev/null) || { echo -e "Error: conda is not installed or cannot be initialised."; exit 1; }
echo -e "Conda is installed at: $CONDA_BASE"

### Sparc install begin, create base environment
echo -e "Installing Sparc environment\n"
$pkg_manager create --name Sparc python=3.10 -y || { echo -e "Error: Failed to create Sparc conda environment"; exit 1; }
conda env list | grep -w 'Sparc' >/dev/null 2>&1 || { echo -e "Error: Conda environment 'Sparc' does not exist after creation."; exit 1; }

# Load newly created Sparc environment
echo -e "Loading Sparc environment\n"
source ${CONDA_BASE}/bin/activate ${CONDA_BASE}/envs/Sparc || { echo -e "Error: Failed to activate the Sparc environment."; exit 1; }
[ "$CONDA_DEFAULT_ENV" = "Sparc" ] || { echo -e "Error: The Sparc environment is not active."; exit 1; }
echo -e "Sparc environment activated at ${CONDA_BASE}/envs/Sparc"

# install required conda packages
echo -e "Instaling conda requirements\n"

CONDA_OVERRIDE_CUDA="$cuda" $pkg_manager install \
    pip pandas matplotlib numpy"<2.0.0" biopython scipy rdkit pytorch prody pdbfixer seaborn libgfortran5 tqdm \
    jupyter ffmpeg pyrosetta fsspec py3dmol chex dm-haiku flax"<0.10.0" dm-tree joblib ml-collections immutabledict \
    optax 'jax>=0.4,<=0.6.0' 'jaxlib>=0.4,<=0.6.0=*cuda*' cuda-nvcc cudnn -c conda-forge -c nvidia  --channel https://conda.rosettacommons.org -y \
|| { echo -e "Error: Failed to install conda packages."; exit 1; }


# install ColabDesign
echo -e "Installing ColabDesign\n"
pip3 install git+https://github.com/sokrypton/ColabDesign.git --no-deps || { echo -e "Error: Failed to install ColabDesign"; exit 1; }
python -c "import colabdesign" >/dev/null 2>&1 || { echo -e "Error: colabdesign module not found after installation"; exit 1; }

# register the Sparc environment as a jupyter kernel for run_sparc_design.ipynb
echo -e "Registering Sparc jupyter kernel\n"
python -m ipykernel install --user --name Sparc --display-name "Sparc" || { echo -e "Error: Failed to register Sparc jupyter kernel"; exit 1; }

# AlphaFold2 weights
echo -e "Downloading AlphaFold2 model weights \n"
params_dir="${install_dir}/params"
params_file="${params_dir}/alphafold_params_2022-12-06.tar"

# download AF2 weights
mkdir -p "${params_dir}" || { echo -e "Error: Failed to create weights directory"; exit 1; }
wget -O "${params_file}" "https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar" || { echo -e "Error: Failed to download AlphaFold2 weights"; exit 1; }
[ -s "${params_file}" ] || { echo -e "Error: Could not locate downloaded AlphaFold2 weights"; exit 1; }

# extract AF2 weights
tar tf "${params_file}" >/dev/null 2>&1 || { echo -e "Error: Corrupt AlphaFold2 weights download"; exit 1; }
tar -xvf "${params_file}" -C "${params_dir}" || { echo -e "Error: Failed to extract AlphaFold2weights"; exit 1; }
[ -f "${params_dir}/params_model_5_ptm.npz" ] || { echo -e "Error: Could not locate extracted AlphaFold2 weights"; exit 1; }
rm "${params_file}" || { echo -e "Warning: Failed to remove AlphaFold2 weights archive"; }

#optionally install ligandMPNN from https://github.com/LPDI-EPFL/LigandMPNN.git
# python dependencies (torch, prody, numpy, biopython, scipy, ml-collections, dm-tree) are already in the Sparc environment
if [ "$install_ligandmpnn" = true ]; then
    echo -e "Installing LigandMPNN\n"
    ligandmpnn_dir="${install_dir}/LigandMPNN"
    git clone https://github.com/LPDI-EPFL/LigandMPNN.git "${ligandmpnn_dir}" || { echo -e "Error: Failed to clone LigandMPNN"; exit 1; }

    # download LigandMPNN weights
    echo -e "Downloading LigandMPNN model weights\n"
    (cd "${ligandmpnn_dir}" && bash get_model_params.sh "./model_params") || { echo -e "Error: Failed to download LigandMPNN weights"; exit 1; }
    [ -s "${ligandmpnn_dir}/model_params/ligandmpnn_v_32_010_25.pt" ] || { echo -e "Error: Could not locate downloaded LigandMPNN weights"; exit 1; }
    echo -e "LigandMPNN installed at ${ligandmpnn_dir}"
fi

#optionally install RFDiffusionAllAtom from https://github.com/baker-laboratory/rf_diffusion_all_atom.git
# RFDiffusionAllAtom runs inside its own apptainer container, so no python packages are installed here
if [ "$install_rfdaa" = true ]; then
    echo -e "Installing RFDiffusionAllAtom\n"
    rfdaa_dir="${install_dir}/rf_diffusion_all_atom"
    command -v apptainer >/dev/null 2>&1 || { echo -e "Warning: apptainer not found, it is required to run RFDiffusionAllAtom (https://apptainer.org/docs/admin/main/installation.html)"; }
    git clone https://github.com/baker-laboratory/rf_diffusion_all_atom.git "${rfdaa_dir}" || { echo -e "Error: Failed to clone RFDiffusionAllAtom"; exit 1; }

    # initialise RoseTTAFold-All-Atom submodule
    (cd "${rfdaa_dir}" && git submodule init && git submodule update) || { echo -e "Error: Failed to initialise RFDiffusionAllAtom submodules"; exit 1; }

    # download container
    echo -e "Downloading RFDiffusionAllAtom container\n"
    wget -O "${rfdaa_dir}/rf_se3_diffusion.sif" "http://files.ipd.uw.edu/pub/RF-All-Atom/containers/rf_se3_diffusion.sif" || { echo -e "Error: Failed to download RFDiffusionAllAtom container"; exit 1; }
    [ -s "${rfdaa_dir}/rf_se3_diffusion.sif" ] || { echo -e "Error: Could not locate downloaded RFDiffusionAllAtom container"; exit 1; }

    # download weights (config/inference/aa.yaml expects them in the repository root)
    echo -e "Downloading RFDiffusionAllAtom model weights\n"
    wget -O "${rfdaa_dir}/RFDiffusionAA_paper_weights.pt" "http://files.ipd.uw.edu/pub/RF-All-Atom/weights/RFDiffusionAA_paper_weights.pt" || { echo -e "Error: Failed to download RFDiffusionAllAtom weights"; exit 1; }
    [ -s "${rfdaa_dir}/RFDiffusionAA_paper_weights.pt" ] || { echo -e "Error: Could not locate downloaded RFDiffusionAllAtom weights"; exit 1; }
    echo -e "RFDiffusionAllAtom installed at ${rfdaa_dir}"
fi

#optionally install AF3 from https://github.com/google-deepmind/alphafold3.git
# AF3 requires python>=3.12 and a newer jax than ColabDesign, so it gets its own Sparc_AF3 environment
if [ "$install_af3" = true ]; then
    echo -e "Installing AlphaFold3\n"
    af3_dir="${install_dir}/alphafold3"
    git clone https://github.com/google-deepmind/alphafold3.git "${af3_dir}" || { echo -e "Error: Failed to clone AlphaFold3"; exit 1; }

    # create AF3 environment with HMMER and build tools for the C++ extensions
    $pkg_manager create --name Sparc_AF3 python=3.12 hmmer=3.4 cmake ninja cxx-compiler zlib pip -c conda-forge -c bioconda -y || { echo -e "Error: Failed to create Sparc_AF3 conda environment"; exit 1; }
    source ${CONDA_BASE}/bin/activate ${CONDA_BASE}/envs/Sparc_AF3 || { echo -e "Error: Failed to activate the Sparc_AF3 environment."; exit 1; }
    [ "$CONDA_DEFAULT_ENV" = "Sparc_AF3" ] || { echo -e "Error: The Sparc_AF3 environment is not active."; exit 1; }

    # install AF3 and build chemical components data
    pip3 install "${af3_dir}" || { echo -e "Error: Failed to install AlphaFold3"; exit 1; }
    build_data || { echo -e "Error: Failed to build AlphaFold3 data"; exit 1; }
    python -c "import alphafold3" >/dev/null 2>&1 || { echo -e "Error: alphafold3 module not found after installation"; exit 1; }
    conda deactivate

    # weights cannot be downloaded automatically and databases are ~630 GB, so leave these to the user
    echo -e "AlphaFold3 installed at ${af3_dir} in the Sparc_AF3 environment"
    echo -e "NOTE: AlphaFold3 model weights must be requested from Google (see https://github.com/google-deepmind/alphafold3#obtaining-model-parameters) and placed in ${af3_dir}/models"
    echo -e "NOTE: download the AlphaFold3 databases with: bash ${af3_dir}/fetch_databases.sh ${af3_dir}/databases\n"
fi

# finish
conda deactivate
echo -e "Sparc environment set up\n"

############################################################################################################
############################################################################################################
################## cleanup
echo -e "Cleaning up ${pkg_manager} temporary files to save space\n"
$pkg_manager clean -a -y
echo -e "$pkg_manager cleaned up\n"

################## finish script
t=$SECONDS 
echo -e "Successfully finished Sparc installation!\n"
echo -e "Activate environment using command: \"$pkg_manager activate Sparc\""
echo -e "\n"
echo -e "Installation took $(($t / 3600)) hours, $((($t / 60) % 60)) minutes and $(($t % 60)) seconds."