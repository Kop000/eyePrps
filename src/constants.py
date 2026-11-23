from scipy.stats import loguniform
class Config:
    _instance = None  # 单例实例

    def __new__(cls, *args, **kwargs): 
        if not cls._instance:
            cls._instance = super(Config, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return 
        self._initialized = True

        # 默认参数
        self.model = "lstm"
        self.tunesets = 10
        self.tune = False
        self.wordvectors = "none"
        self.pretrain = False
        self.batch_subjects = True
        self.subj_mean = False
        self.save_errors = None
        self.seed = 66
        self.cudaid = 0
        self.test = False
        self.plot = True
        self.smash = False
        self.label = "group1"
        self.rawlabel = "Reading&voc(GSRT Quotient)"
        # L2 supervision target. ``label_gsrt_median`` is constructed at
        # runtime from ``rawlabel`` using one score per subject.
        self.gsrt_median_label = "label_gsrt_median"
        self.num_test_subjects = 10
        self.class_num = 2
        self.mission = "classification" #"classification" # prediction
        self.tune_minepoch = 15
        self.tune_maxepoch = 80
        self.final_minepoch = 15
        self.final_maxepoch = 80
        self.feature_level = "sentence" #word, sentence
        self.Xsubj_num = 16
        self.shuffle = True
        # Control experiment: shuffle time order within each sentence sequence.
        self.shuffle_seq_control = False
        self.shuffle_word_order_control = False
        # Control experiment: shuffle sentence order within each subject batch.
        self.shuffle_subject_sentences_control = False
        self.demo = False
        self.L1 = self.demo
        self.L2 = True
        self.LHQ = self.L2
        self.strict_clean = False #L2上严格清洗 能力l1和母语不一致的
        self.l2statistic = False #L2单独的统计分析
        self.dataanalysis_plot = True #数据统计分析图
        self.use_data_augmentation = True  # 是否使用数据增强
        self.langcol = "label_l2pro_relax"#"GSRT Quotient"#"label_l2dom" #"label_l2pro_relax" #"label_l2dom" # label_l2pro_relax"11.1 [Rating for current ability] Language 1"
        # 正则化和数据增强控制开关
        self.use_dropout =  False  # 是否使用dropout正则化
        self.use_weight_decay = False  # 是否使用权重衰减
        self.use_attention = True  # 是否使用注意力机制
        self.use_attention_dropout = True  # 是否使用注意力层的dropout

        self.hyperparameter_space = {
            "cnn": {
                "batch_size": [8, 16, 32, 64, 128],
                "lr": loguniform.rvs(1e-5, 1e-1, size=15),
                "dropout": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],  # 增加dropout防止过拟合
                "conv1_channels": [5, 10, 15, 20, 25, 30],
                "conv1_kernel": [3, 5],
                "pool1": ["avg", "max"],
                "conv2_channels": [10, 20, 30, 40, 50],
                "conv2_kernel": [3, 5],
                "linear1_out": [10, 20, 30, 40, 50, 60],
                # "decision_boundary": loguniform.rvs(0.35, 0.65, size=20),
                "output_size": [self.class_num]
            },
            "lstm": {
                "batch_size": [4, 6, 8, 16],
                "lr": loguniform.rvs(1e-5, 1e-3, size=15), 
                "lstm_hidden_size": [16, 32, 64, 128],  
                "dropout": [0.3, 0.4, 0.5, 0.6],  
                # "decision_boundary": loguniform.rvs(0.3, 0.7, size=20),  
                "output_size": [self.class_num],
                "attention_heads": [2, 4, 8],  
                "attention_dropout": [0.1, 0.2, 0.3, 0.4] 
            },
            "lightllama": {
                "dim": [128, 192, 256], 
                "n_layers": [4, 5, 6], 
                "n_heads": [6, 8, 12], 
                "dropout": [0.1, 0.15, 0.2],  
                "weight_decay": [1e-5, 5e-5, 1e-4],  
                "output_size": [self.class_num],
                "batch_size": [16, 24, 32],  
                "lr": loguniform.rvs(1e-4, 1e-3, size=10), 
            },
            "rcp_mlp": {
                "batch_size": [8, 16, 32, 64],
                "lr": loguniform.rvs(1e-5, 1e-2, size=15),
                "hidden_dim": [64, 128, 256, 512],
                "dropout_rate": [0.3, 0.4, 0.5, 0.6],
                "max_seq_len": [50, 100, 150, 200],
                "output_size": [self.class_num]
            },
            "rcp_lit": {
                "batch_size": [4, 8, 16, 32],
                "lr": loguniform.rvs(1e-5, 1e-3, size=15),
                "hidden_dim": [64, 128, 256],
                "dropout_rate": [0.2, 0.25, 0.3, 0.35],
                "num_heads": [4, 8, 12],
                "encoder_ff_dim": [64, 128, 256],
                "max_seq_len": [100, 150, 200, 250],
                "output_size": [self.class_num]
            }
        }

        self.default_params = {
            "cnn": {
                "epochs": 120,
                "batch_size": self.Xsubj_num,
                "lr": 2.7e-5,
                "dropout": 0.5,  
                "conv1_channels": 20,
                "conv1_kernel": 3,
                "pool1": "max",
                "conv2_channels": 50,
                "conv2_kernel": 5,
                "linear1_out": 20,
                "output_size": self.class_num,
                "decision_boundary": 0.5,
                
                "hidden_dim": 40,
                "conv_kernel_size": 3,
                "pooling_kernel_size": 2,
                "fc_hidden_dim1": 50,
                "fc_hidden_dim2": 20,
                "fc_dropout": 0.3
            },
            "lstm": {
                "epochs": 50,
                "batch_size": 8,
                "lr": 1e-4,
                "weight_decay": 1e-5,
                "lstm_hidden_size": 32,
                "dropout": 0.2,
                "output_size": self.class_num,
                "attention_heads": 4,
                "attention_dropout": 0.1,
                "attention": False
            },
            "lightllama": {
                "dim": 192,  # 稍微增加模型容量
                "n_layers": 5,  # 增加深度
                "n_heads": 8,  # 增加注意力头
                "dropout": 0.1,  # 适度的dropout
                "weight_decay": 1e-5,  # 适中的权重衰减
                "label_smoothing": 0.1,  # 增加标签平滑
                "output_size": self.class_num,
                "epochs": 70,  # 增加训练轮数
                "batch_size": 16,
                "lr": 5e-4,  # 稍高的学习率
                "warmup_ratio": 0.15,
                "scheduler": "cosine",
                "gradient_clip": 1.0,  # 添加梯度裁剪
                "focal_loss_alpha": 0.25,  # 使用Focal Loss
                "focal_loss_gamma": 2.0,
                "attention_dropout": 0.05
            },
            "rcp_mlp": {
                "epochs": 100,
                "batch_size": 16,
                "lr": 0.001,
                "hidden_dim": 128,
                "dropout_rate": 0.5,
                "max_seq_len": 100,
                "output_size": self.class_num,
                "lstm_dropout": 0.1,
                "fc_dropout": 0.5
            },
            "rcp_lit": {
                "epochs": 120,
                "batch_size": 8,
                "lr": 0.0001,
                "hidden_dim": 128,
                "dropout_rate": 0.25,
                "num_heads": 8,
                "encoder_ff_dim": 128,
                "max_seq_len": 165,
                "output_size": self.class_num
            },
        }
        if self.feature_level == "word":
            self.sti_features = [
                "subj",
                "text_id",
                "sn",
                "wn",
            ]
            self.features = [
                # "control(ANT Alerting)",
                # "Planning&ReasoningAbilitie(Raven's Raw Scores)",
                # "group2",
                # "group3",
                # "project",
                "TRIAL_DWELL_TIME",
                "TRIAL_FIXATION_COUNT",
                # "TRIAL_IA_COUNT",
                # "TRIAL_INDEX",
                "IA_RUN_COUNT",
                "IA_DWELL_TIME",
                "IA_FIRST_FIXATION_DURATION",
                "IA_FIRST_FIXATION_TIME",
                "IA_SECOND_FIXATION_DURATION",
                "IA_SECOND_FIXATION_TIME",
                # 'IA_THIRD_FIXATION_DURATION',
                # 'IA_THIRD_FIXATION_TIME',
                "IA_REGRESSION_IN_COUNT",
                "IA_REGRESSION_OUT_COUNT",
                "IA_REGRESSION_PATH_DURATION",
                "Skip_Count",
                "Count_Regress_Out" #这个变量不清楚是怎么计算的，每个句子回看的计数，理论上就是IA_REGRESSION_OUT_COUNT在句子上累加啊，但数据不是如此
            ]
            self.L1plusdemo = [
                "gender", "Age", "PPVT Normed", "Raven’s Raw Scores", "Astronomy", "Engineer", "Environment", "Math", "Physics", "Technology"
            ]
            self.L2changelable = [
                # "gender",
                # "11.1 [Rating for current ability] Language 1", #lable不用放，这是lable，语言最好的
                # "lang1sum"
            ]
            
        else:
            self.sti_features = [
                "subj",
                "text_id",
                "sn"
            ]
            self.features = [
                "TRIAL_DWELL_TIME",
                "TRIAL_FIXATION_COUNT",
                # "TRIAL_IA_COUNT",
                # "TRIAL_INDEX",
                "Skip_Count",
                "Count_Regress_Out",
            ]
            self.L2changelable = [
                # "gender",
                # "11.1 [Rating for current ability] Language 1", #lable不用放，这是lable，语言最好的
                # "lang1sum"
            ]
        self.etsheet2 = [
            "ID",
            'Gender', 'Age',
            'ANT Alerting', 'ANT Orienting', 'ANT Conflict',
            'LNS Weighted',
            'GSRT Quotient',
            'PPVT Normed',
            'Raven’s N Trials',
            'TOH RT', 
            'Astronomy', 'Engineer', 'Environment', 'Math', 'Physics', 'Technology'
        ]
