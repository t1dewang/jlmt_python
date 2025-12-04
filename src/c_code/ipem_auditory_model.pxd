# ipem_auditory_model.pxd
# Modernized for Cross-Platform Compatibility

cdef extern from "IPEMAuditoryModel.h":
    void IPEMAuditoryModel_Setup(
        int inNumOfChannels,     
        double inFirstFreq,
        double inFreqDist,
        const char* inInputFileName,
        const char* inInputFilePath,
        const char* inOutputFileName,
        const char* inOutputFilePath,
        double inSampleFrequency,
        int inSoundFileFormat 
    )

    int IPEMAuditoryModel_Process() 