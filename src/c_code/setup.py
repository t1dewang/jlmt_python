from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy 


source_files = [
    "ipem_auditory_model.pyx",      
    "IPEMAuditoryModel.c",          
    
    "library/command.c",
    "library/filenames.c",
    "library/pario.c",
    "library/sigio.c",
    
    "audiprog/Audimod.c",
    "audiprog/AudiProg.c",
    "audiprog/cpu.c",
    "audiprog/cpupitch.c",
    "audiprog/decimation.c",
    "audiprog/ecebank.c",
    "audiprog/filterbank.c",
    "audiprog/Hcmbank.c"
]

extensions = [
    Extension(
        name="ipem_auditory_model", 
        sources=source_files,
        include_dirs=[".", "library", "audiprog", numpy.get_include()],
        # extra_compile_args=["-w"],
    )
]

setup(
    name="ipem_auditory_model",
    ext_modules=cythonize(extensions, language_level=3),
)