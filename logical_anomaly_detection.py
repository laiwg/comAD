import glob
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from utils_area import compute_imagewise_retrieval_metrics, get_component_area_list, get_sub_image_component_histo, \
    get_best_koffset_for_binary, binary_subimage_get_area_and_color, binary_subimage_get_patch_area
from filter_algorithm import filter_bg_noise
import torch.nn.functional as F

def get_test_subimage_info(files, sub, k_offset, dbscan, nn_area,nn_color,nn_patch_area,nn_component,score_test_all,area_test_all,color_test_all,
                           patch_area_test_all,histo_test_all):
    # combination of get_area_and_color  and   histo_compute
    area_test, color_test = binary_subimage_get_area_and_color(files, sub, k_offset)

    area_test_normal =area_test/(np.mean(area_test)+0.0001)
    dis_area, indices = nn_area.kneighbors(area_test_normal)
    score_test_all += dis_area
    area_test_all.append(area_test_normal)


    color_test_normal = color_test / (np.mean(color_test) + 0.0001)
    dis_color,indices=nn_color.kneighbors(color_test_normal)
    score_test_all += dis_color
    color_test_all.append(color_test_normal)


    #patch area
    patch_area_test = binary_subimage_get_patch_area(files, sub, k_offset)
    patch_area_test_normal=F.normalize(patch_area_test,dim=1)
    dis_patch_area,indices =nn_patch_area.kneighbors(patch_area_test_normal)
    dis_patch_area=dis_patch_area/(np.mean(dis_patch_area)+0.0001)
    score_test_all += dis_patch_area

    patch_area_test_all.append(patch_area_test_normal)

    # histo
    histo_test = get_sub_image_component_histo(files, sub, k_offset, dbscan, nn_component)
    dis_histo,indices =nn_component.kneighbors(histo_test)
    dis_histo=dis_histo/(np.mean(dis_histo)+0.00001)
    score_test_all+=dis_histo
    histo_test_all.append(histo_test)
    return score_test_all,area_test_all,color_test_all, patch_area_test_all,histo_test_all







def get_test_class_info(score_test_all, area_test_all, color_test_all, nn_train_area_and_color):
    area_test_all_numpy = np.concatenate(area_test_all, axis=1)
    color_test_all_numpy = np.concatenate(color_test_all, axis=1)
    test_area_color = np.concatenate((area_test_all_numpy, color_test_all_numpy), axis=1)
    dis_test_area_color, _ = nn_train_area_and_color.kneighbors(test_area_color)
    dis_test_area_color = np.mean(dis_test_area_color, axis=1)
    score_test_all = score_test_all + dis_test_area_color
    return score_test_all
#score of a metric,each sub_image
def sub_image_level_score_for_scalar_metric(test_metric,nn_of_metric,score_of_metric,alpha=1):
    dis_metric,indices=nn_of_metric.kneighbors(test_metric)
    dis_metric=np.mean(dis_metric,axis=1)*alpha
    score_of_metric +=dis_metric


def sub_image_level_score_for_vector_metric(test_metric,nn_of_metric,score_of_metric,alpha=1):
    dis_metric,indices=nn_of_metric.kneighbors(test_metric)
    dis_metric=np.mean(dis_metric,axis=1)*alpha
    score_of_metric +=dis_metric


subdict={}
class_num = 0
auroc_log = 0
auroc_stru = 0
auroc_all = 0
classlist = [ 'juice_bottle', 'screw_bag', 'pushpins', 'splicing_connectors','breakfast_box']
sourcepath = '.'
for classname in classlist:
    train_file_path = f'{sourcepath}/{classname}_heat/train'
    trainfiles = sorted(glob.glob(train_file_path+'/*'), key=lambda x: int(x.split('/')[-1]))

    tegood_file_path = f'{sourcepath}/{classname}_heat/test/good'
    tegoodfiles = sorted(glob.glob(tegood_file_path+'/*'), key=lambda x: int(x.split('/')[-1]))

    telogical_file_path = f'{sourcepath}/{classname}_heat/test/logical_anomalies'
    telogicalfiles = sorted(glob.glob(telogical_file_path+'/*'), key=lambda x: int(x.split('/')[-1]))

    testrufile_path = f'{sourcepath}/{classname}_heat/test/stru'
    testrufiles = sorted(glob.glob(testrufile_path+'/*'), key=lambda x: int(x.split('/')[-1]))

    valfile_path = f'{sourcepath}/{classname}_heat/test/validation'
    valfiles = sorted(glob.glob(valfile_path+'/*'), key=lambda x: int(x.split('/')[-1]))
    knn = 5

    # total 3 score , dis_hist_score,dis_area_color_score  and dis_patch_area_score

    score_tegood_all = 0
    score_telogical_all = 0
    score_testru_all = 0

    area_train_all = []
    area_tegood_all = []
    area_tlogical_all =[]
    area_stru_all = []

    patch_area_train_all=[]
    patch_area_tegood_all=[]

    color_train_all = []
    color_tegood_all =[]
    color_tlogical_all = []
    color_stru_all = []


   
    subdict[f'{classname}'] = filter_bg_noise(sourcepath,classname)
    for sub in subdict[f'{classname}']: # example "screw-bag"
        #*********************************************************
        #get train parameters
        # #get the k_offset
        k_offset = get_best_koffset_for_binary(trainfiles, sub)

        # get train_data
        # area_train and color_train
        area_train, color_train = binary_subimage_get_area_and_color(trainfiles, sub, k_offset)
        area_train_normal=area_train/(np.mean(area_train)+0.0001)
        nn_area = NearestNeighbors(n_neighbors=knn)
        nn_area.fit(area_train_normal)
        #nn is nearest  neighbore
        area_train_all.append(area_train_normal)

        color_train_normal=color_train/(np.mean(color_train)+0.0001)
        nn_color=NearestNeighbors(n_neighbors=knn)
        nn_color.fit(color_train_normal)
        color_train_all.append(color_train_normal)

        #train_patch_area (is a 4 element vector)
        patch_area_train=binary_subimage_get_patch_area(trainfiles,sub,k_offset)
        patch_area_train_normal=F.normalize(patch_area_train,dim=1)

        nn_patch_area=NearestNeighbors(n_neighbors=knn)
        nn_patch_area.fit(patch_area_train_normal)
        patch_area_train_all.append(patch_area_train_normal)

        #train component, used for compute histo, not for score
        component_area_list = get_component_area_list(trainfiles, sub, k_offset)
        component_area = np.asarray(component_area_list)
        nn_component = NearestNeighbors(n_neighbors=knn)
        nn_component.fit(component_area)

        #*************************************
        #dbscan
        component_area_mean = np.mean(component_area)
        dbscan_r = component_area_mean*0.1
        dbscan_min = 10
        dbscan = DBSCAN(eps=dbscan_r, min_samples=dbscan_min)
        dbscan.fit(component_area)


        #train_histo
        histo_train = get_sub_image_component_histo(trainfiles, sub, k_offset, dbscan, nn_component)
        histo_train_normal = F.normalize(histo_train,dim=1)
        nn_component_histo = NearestNeighbors(n_neighbors=knn)
        nn_component_histo.fit(histo_train_normal)

        

        #****************************
        #collect info about  test dataset
        # compute test metric in sub_image level
        #test area color and histo
        area_tegood_all, color_tegood_all, histo_tegood_all = get_test_subimage_info(area_tegood_all,color_tegood_all,tegoodfiles, sub, k_offset, dbscan, nn_component)
        area_tlogical_all, color_tlogical_all, histo_tlogical_all = get_test_subimage_info(area_tlogical_all,color_tlogical_all,telogicalfiles, sub, k_offset, dbscan, nn_component)
        area_stru_all, color_stru_all, histo_stru_all = get_test_subimage_info(area_stru_all, color_stru_all,testrufiles, sub, k_offset, dbscan, nn_component)

        #test  patch_area
        patch_area_test_good = binary_subimage_get_patch_area(tegoodfiles, sub, k_offset)
        patch_area_test_logical = binary_subimage_get_patch_area(telogicalfiles, sub, k_offset)
        patch_area_test_structure = binary_subimage_get_patch_area(testrufiles, sub, k_offset)

        #************************************************************************************
        #test score

        #test area score
        sub_image_level_score_for_scalar_metric(area_tegood_all, nn_area, score_tegood_all, alpha=1)
        sub_image_level_score_for_scalar_metric(area_tlogical_all, nn_area, score_telogical_all, alpha=1)
        sub_image_level_score_for_scalar_metric(area_stru_all, nn_area, score_testru_all, alpha=1)
        # test color score
        sub_image_level_score_for_scalar_metric(color_tegood_all, nn_color, score_tegood_all, alpha=1)
        sub_image_level_score_for_scalar_metric(color_tlogical_all, nn_color, score_telogical_all, alpha=1)
        sub_image_level_score_for_scalar_metric(color_stru_all, nn_color, score_testru_all, alpha=1)
        # test histo score
        sub_image_level_score_for_vector_metric(histo_tegood_all, nn_component_histo, score_tegood_all, alpha=1)
        sub_image_level_score_for_vector_metric(histo_tlogical_all, nn_component_histo, score_telogical_all, alpha=1)
        sub_image_level_score_for_vector_metric(histo_stru_all, nn_component_histo, score_testru_all, alpha=1)
        #test patch area score
        sub_image_level_score_for_vector_metric(patch_area_test_good,nn_patch_area,score_tegood_all,alpha=1)
        sub_image_level_score_for_vector_metric(patch_area_test_logical, nn_patch_area, score_telogical_all, alpha=1)
        sub_image_level_score_for_vector_metric(patch_area_test_structure, nn_patch_area, score_testru_all, alpha=1)

        #****************************************
        # end of sub_image process



    #data of training dataset
    area_train_all_numpy = np.concatenate(area_train_all, axis=1)
    color_train_all_numpy = np.concatenate(color_train_all, axis=1)
    
    # this is A1,A2..Ak,Co1,Co2,...,Cok, fomular 4 in paper
    train_area_and_color = np.concatenate((area_train_all_numpy, color_train_all_numpy), axis=1)
    nn_train_area_and_color = NearestNeighbors(n_neighbors=knn)
    nn_train_area_and_color.fit(train_area_and_color)


    #testgood
    score_tegood_all = get_test_class_info(score_tegood_all, area_tegood_all, color_tegood_all, nn_train_area_and_color)
    #testlogical
    score_telogical_all = get_test_class_info(score_telogical_all, area_tlogical_all, color_tlogical_all, nn_train_area_and_color)
    #teststru
    score_testru_all = get_test_class_info(score_testru_all, area_stru_all, color_stru_all, nn_train_area_and_color)

    gt_test_good = [False for i in range(score_tegood_all.shape[0])]
    gt_test_logical = [True for i in range(score_telogical_all.shape[0])]
    gt_test_stru = [True for i in range(score_testru_all.shape[0])]

    # combine 3 sub_directory into 1
    all_scores = np.concatenate((score_tegood_all, score_telogical_all, score_testru_all), axis=0).astype(np.float32)
    all_scores_good_and_logical = np.concatenate((score_tegood_all, score_telogical_all), axis=0).astype(np.float32)
    all_scores_good_and_structure = np.concatenate((score_tegood_all, score_testru_all), axis=0).astype(np.float32)
    # ground truth
    all_labels_good_and_logical = gt_test_good + gt_test_logical
    all_labels_good_and_structure = gt_test_good + gt_test_stru
    all_labels = gt_test_good + gt_test_logical + gt_test_stru

    #compute auroc
    auroc_all_good_logical = compute_imagewise_retrieval_metrics(all_scores_good_and_logical, all_labels_good_and_logical)['auroc']
    auroc_all_good_and_structure = compute_imagewise_retrieval_metrics(all_scores_good_and_structure, all_labels_good_and_structure)['auroc']
    auroc_allscore = compute_imagewise_retrieval_metrics(all_scores, all_labels)['auroc']
   
    print(f'{classname} auroc_logical: {auroc_all_good_logical} auroc_stru: {auroc_all_good_and_structure} auroc_all: {auroc_allscore}')
    class_num = class_num + 1
    auroc_log = auroc_log + auroc_all_good_logical
    auroc_stru = auroc_stru + auroc_all_good_and_structure
    auroc_all = auroc_all + auroc_allscore

auroc_log = auroc_log /class_num
auroc_stru = auroc_stru /class_num
auroc_all = auroc_all /class_num
print(f'average logical {auroc_log}, average stru {auroc_stru}, average all {auroc_all}')
