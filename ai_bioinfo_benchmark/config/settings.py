import os
from pathlib import Path
from pydantic import BaseModel
from typing import Literal

INITIAL = """ 
Given the predefined pipeline steps below, select exactly ONE tool for each step.

Follow these rules strictly:
- Output exactly one tool per step (no more, no less)
- Each tool must be a specific, standalone tool (not a toolkit, suite, or ecosystem)
- Do not output meta-tools or multi-function frameworks (e.g. SAMtools, GATK, Bioconductor)
- Do not include QC tools (e.g. FastQC, Trimmomatic, fastp, MultiQC)
- Prefer widely used, well-benchmarked tools from the literature
"""

TASKS_1 = {
   "genome_assembly":
        "1. "
        "Propose a pipeline with specific tools to assemble a genome "
        "from short-read Illumina sequencing data, "
        "including assembly and polishing steps. ",

    "variant_calling":
        "Propose a pipeline with specific tools to identify single nucleotide variants "
        "and indels from short-read Illumina sequencing data aligned to a reference genome, "
        "including read alignment, duplicate handling, and variant calling. ",
    
    "rna_seq":
        "Propose a pipeline with specific tools to perform RNA-seq analysis "
        "from short-read Illumina data aligned to a reference genome, "
        "including read alignment and transcript quantification. "
        "Do not include de novo assembly. ",

    "homology_search":
        "Propose a pipeline with specific tools to perform protein homology search "
        "and functional annotation of predicted protein sequences, "
        "including sequence similarity search against a reference database "
        "and domain or motif identification. Avoid metagenomics-specific tools. ",    
        
    "read_alignment": #maybe change with rna_seq
        "Propose a bioinformatics pipeline with specific tools "
        "to align short-read Illumina sequencing data to a reference genome, "
        "including any necessary preprocessing and post-processing steps."
        }

TASKS = {
    "genome_assembly":
        "Select exactly one tool for each step in the following genome assembly pipeline:\n"
        "1. Read-based error correction of sequencing data prior to assembly\n"
        "2. De novo genome assembly from short-read Illumina data\n",
    
    "variant_detection":
        "Select exactly one tool for each step in the following variant detection pipeline:\n"
        "1. Paired-end short-read alignment optimized for split-read and discordant pair detection\n"
        "2. Copy number variation using read-depth information\n"
        "3. Structural variant detection using aligned reads\n",

    "RNA-seq":
        "Select exactly one tool for each step in the following transcriptome analysis pipeline:\n"
        "1. RNA-seq read alignment to a reference genome\n"
        "2. Differential exon usage analysis from aligned reads\n" 
        "3. Fusion transcript detection from aligned reads\n"
        "4. Diffential expression analysis from expression data\n", #might throw?
    
    "Phylogeny":
        "Select exactly one tool for each step in the following phylogenetic analysis pipeline:\n"
        "1. Remote homology detection using profile-based methods to identify evolutionarily related protein sequences\n"
        "2. Multiple sequence alignment of homologous sequences\n"
        "3. Maximum likelihood phylogenetic tree construction\n"
}

class GenomeAssemblyPipeline(BaseModel):
    error_correction: Literal[
        "musket", "bless", "lighter", "quake", "bfc"
    ]

    assembler: Literal[
        "velvet", "spades", "soapdenovo", "abyss", "sga"
    ]
    
    def to_list(self):
        return [self.error_correction, self.assembler]

class VariantDetectionPipeline(BaseModel):
    aligner: Literal[
        "bwa", "bowtie", "gsnap", "star"
    ]
    cnv_detection: Literal[
        "cnvnator", "freec", "cnvseq", "readdepth", "bicseq", "cnvnorm"
    ]
    structural_variant: Literal[
        "delly", "lumpy", "breakdancer", "crest", "gasvpro"
    ]
    
    def to_list(self):
        return [
            self.aligner,
            self.cnv_detection,
            self.structural_variant
        ]

class RNASeqPipeline(BaseModel):
    aligner: Literal[
        "hisat", "star", "gsnap", "clc", "novoalign"
    ]
    splicing: Literal[
        "mats", "dexseq", "diffsplice", "dsgseq"
    ]
    fusion: Literal[
        "arriba", "starfusion", "starseqr", "ericscript", "chimpipe","fusioncatcher"
    ]
    expression: Literal[
        "rdiffparam", "seqgsea", "dsgseq", "dexseq"
    ]

    def to_list(self):
        return [
            self.aligner,
            self.splicing,
            self.fusion,
            self.expression
        ]

class PhylogenyPipeline(BaseModel):
    homology_search: Literal[
        "blastmegan", "diamondmegan", "phymmbl", "hmmer"
    ]
    msa: Literal[
         "clustalomega", "muscle", "kalign","mafft"
    ]
    tree: Literal[
        "raxml", "fasttree", "phyml"
    ]

    def to_list(self):
        return [
            self.homology_search,
            self.msa,
            self.tree
        ]

TASK_TO_MODEL = {
    "genome_assembly": GenomeAssemblyPipeline,
    "variant_detection": VariantDetectionPipeline,
    "RNA-seq": RNASeqPipeline,
    "Phylogeny": PhylogenyPipeline
}

PROMPTS = {
    "naive": "Suggest a simple pipeline to solve the task.",
    "expert": "You are an expert bioinformatician. "
    "Suggest a concise, reproducible pipeline prioritizing accuracy and well-benchmarked tools to solve the task",
    }

MODELS = [
    "google/gemini-2.5-pro",
    "openai/gpt-5.4",
    "openai/gpt-5.4-mini",
    "anthropic/claude-sonnet-4-6",
    "deepseek/deepseek-chat"
]

N_RUNS = 1

BASE_DIR = Path(__file__).parent.parent

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_PATH = os.path.join(ROOT, "data/raw/ai_bioinfo_pipeline.csv")
RAW_DATA_PATH = os.path.join(ROOT,"data/raw/ai_bioinfo_pipeline.csv")
PROCESSED_DATA_PATH = os.path.join(ROOT,"data/processed/ai_bioinfo_pipeline_processed.csv")
SCORED_DATA_PATH = os.path.join(ROOT,"data/benchmarks/ai_bioinfo_pipeline_benchmarks.csv") #think wrong
BENCHMARK_PATH = os.path.join(ROOT,"data/benchmarks/tool_benchmark.csv")
FIGURES_PATH = os.path.join(ROOT,"outputs/figures_")

TOOL_ALIASES = {

    # --- Assembly ---
    "SPAdes": "spades",
    "spades": "spades",
    "rnaSPAdes": "spadesrna",
    "SPAdes-rna": "spadesrna",

    "Trinity": "trinity",
    "Trans-ABySS": "transabyss",
    "TransABySS": "transabyss",
    "Oases": "oases",
    "Velvet-Oases": "oases",

    "Pilon": "pilon",               # UNBENCHMARKED
    "Flye": "flye",
    "POLCA": "polca",               # UNBENCHMARKED


    # --- Alignment ---
    "BWA": "bwa",
    "bwa": "bwa",
    "BWA-MEM": "bwa",
    "BWA-MEM2": "bwa",
    "bwa-mem": "bwa",

    "Bowtie2": "bowtie2",           # UNBENCHMARKED (no accuracy)
    "HISAT2": "hisat2",             # maps to "hisat"

    "STAR": "star",


    # --- Processing ---
    "SAMtools": "samtools",         # maps to "sam"
    "samtools": "samtools",
    "Samtools": "samtools",

    "samblaster": "samblaster",     # UNBENCHMARKED


    # --- Variant Calling ---
    "GATK": "gatk",
    "GATK HaplotypeCaller": "gatk",
    "GATK MarkDuplicates": "gatk",
    "GATK BaseRecalibrator": "gatk",
    "GATK BQSR": "gatk",
    "BQSR": "gatk",

    "Picard": "picard",             # UNBENCHMARKED

    "BCFtools": "bcftools",         # UNBENCHMARKED
    "bcftools": "bcftools",

    "FreeBayes": "freebayes",       # UNBENCHMARKED
    "SnpEff": "snpeff",             # UNBENCHMARKED

    "Delly": "delly",
    "Lumpy": "lumpy",
    "Manta": "manta",


    # --- RNA-seq / Transcriptomics ---
    "RSEM": "rsem",                 # UNBENCHMARKED
    "Salmon": "salmon",             # UNBENCHMARKED
    "kallisto": "kallisto",         # UNBENCHMARKED

    "featureCounts": "featurecounts", # UNBENCHMARKED
    "HTSeq": "htseq",               # UNBENCHMARKED

    "StringTie": "stringtie",       # UNBENCHMARKED
    "DESeq2": "deseq2",             # no accuracy
    "RSeQC": "rseqc",               # UNBENCHMARKED

    "TransDecoder": "transdecoder", # UNBENCHMARKED
    "TransRate": "transrate",       # UNBENCHMARKED

    "CD-HIT": "cdhit",
    "cd-hit": "cdhit",
    "CD-HIT-EST": "cdhit",

    "GMAP": "gmap",                 # UNBENCHMARKED


    # --- QC ---
    "BUSCO": "busco",               # UNBENCHMARKED
    "QUAST": "quast",               # UNBENCHMARKED
    "rnaQUAST": "quast",            # UNBENCHMARKED


    # --- Homology / Annotation ---
    "BLAST": "blast",
    "BLAST+": "blast",
    "BLASTp": "blast",
    "blastp": "blast",

    "DIAMOND": "diamond",
    "Diamond": "diamond",

    "InterProScan": "interproscan", # UNBENCHMARKED
    "eggNOG-mapper": "eggnog",      # UNBENCHMARKED
    "HMMER": "hmmer",

    "SignalP": "signalp",           # UNBENCHMARKED
    "TMHMM": "tmhmm",               # UNBENCHMARKED

    "Prodigal": "prodigal",         # UNBENCHMARKED

    "Pfam": "pfam",                 # UNBENCHMARKED
    "CDD": "cdd",                   # UNBENCHMARKED


    # --- Metagenomics ---
    "Kraken2": "kraken",
    "kraken2": "kraken",
    "Bracken": "bracken",           # UNBENCHMARKED

    "MetaPhlAn": "metaphlan",
    "metaphlan": "metaphlan",

    "Centrifuge": "centrifuge",     # UNBENCHMARKED
    "Kaiju": "kaiju",               # UNBENCHMARKED
    "HUMAnN": "humann",             # UNBENCHMARKED

    "MetaBAT": "metabat",           # UNBENCHMARKED
    "MetaBAT2": "metabat",

    "MEGAHIT": "megahit",           # UNBENCHMARKED
    "GTDB-Tk": "gtdbtk",            # UNBENCHMARKED
    "KneadData": "kneaddata",       # UNBENCHMARKED
    "Krona": "krona",               # UNBENCHMARKED


    # --- Other ---
    "MAFFT": "mafft",
}
