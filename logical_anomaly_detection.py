import glob
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from utils_area import compute_imagewise_retrieval_metrics, get_component_area_list, get_sub_image_component_histo, \
    binary_subimage_get_area, binary_subimage_get_area_and_color, binary_subimage_get_patch_area
from filter_algorithm import filter_bg_noise


def get_test_subimage_info(area_test_all, color_test_all, files, sub, k_offset, train_mean, train_std, cmean,
                              cstd, dbscan, nn_component):
    # combination of get_area_and_color  and   histo_compution
    area_test, color_test, _, _ = binary_subimage_get_area_and_color(files, sub, k_offset, train_mean, train_std, cmean,
                                                                 cstd)
    area_test_all.append(area_test)
    color_test_all.append(color_test)
    # test_good_component
    test_histo_numpy = get_sub_image_component_histo(files, sub, k_offset, dbscan, nn_component)
    return area_test_all, color_test_all, test_histo_numpy


def get_test_class_info(score_test_all, area_test_all, color_test_all, nn_train_area_and_color):
    area_test_all_numpy = np.concatenate(area_test_all, axis=1)
    color_test_all_numpy = np.concatenate(color_test_all, axis=1)
    test_area_color = np.concatenate((area_test_all_numpy, color_test_all_numpy), axis=1)
    dis_test_area_color, _ = nn_train_area_and_color.kneighbors(test_area_color)
    dis_test_area_color = np.mean(dis_test_area_color, axis=1)
    score_test_all = score_test_all + dis_test_area_color
    return score_test_all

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
        #get train info and parameters


        #train_area
        area_train, train_mean, train_std, k_offset = binary_subimage_get_area(trainfiles, sub)
        nn_area = NearestNeighbors(n_neighbors=knn)
        nn_area.fit(area_train)
        #nn is nearest  neighbore
        area_train_all.append(area_train)

        #train_patch_area (is a 9 element vector)
        patch_area_train=binary_subimage_get_patch_area(trainfiles,sub,k_offset)
        patch_area_train_all.append(patch_area_train)

        nn_patch_area=NearestNeighbors(n_neighbors=knn)
        nn_patch_area.fit(patch_area_train)


        #train component
        component_area_list = get_component_area_list(trainfiles, sub, k_offset)
        component_area = np.asarray(component_area_list)
        component_area_mean = np.mean(component_area)
        dbscan_r = component_area_mean*0.1
        dbscan_min = 10
        dbscan = DBSCAN(eps=dbscan_r, min_samples=dbscan_min)
        dbscan.fit(component_area)
        #the only dbscan in this program


        nn_component = NearestNeighbors(n_neighbors=knn)
        nn_component.fit(component_area)

        #
        train_histo_numpy = get_sub_image_component_histo(trainfiles, sub, k_offset, dbscan, nn_component)

        nn_component_histo = NearestNeighbors(n_neighbors=knn)
        nn_component_histo.fit(train_histo_numpy)

        
        #train_color
        _, color_train, cmean, cstd = binary_subimage_get_area_and_color(trainfiles, sub, k_offset, train_mean, train_std, 0 ,0)
        color_train_all.append(color_train)

        #****************************
        #collect info about  test dataset

        #test_good
        area_tegood_all, color_tegood_all, tegood_histo_numpy = get_test_subimage_info(area_tegood_all,color_tegood_all,tegoodfiles, sub, k_offset, train_mean, train_std, cmean, cstd,dbscan, nn_component)
        #test_logical
        area_tlogical_all, color_tlogical_all, telogical_histo_numpy = get_test_subimage_info(area_tlogical_all,color_tlogical_all,telogicalfiles, sub, k_offset, train_mean, train_std, cmean, cstd,dbscan, nn_component)
        #test_stru
        area_stru_all, color_stru_all, tstru_histo_numpy = get_test_subimage_info(area_stru_all, color_stru_all,testrufiles, sub, k_offset, train_mean, train_std, cmean, cstd,dbscan, nn_component)

        #collect  patch_area inof
        patch_area_test_good = binary_subimage_get_patch_area(tegoodfiles, sub, k_offset)
        patch_area_test_logical = binary_subimage_get_patch_area(telogicalfiles, sub, k_offset)
        patch_area_test_structure = binary_subimage_get_patch_area(testrufiles, sub, k_offset)

        # compute histo_score in sub_image level
        alpha = 0.5
        beta=0.4
        # beta is used for balance patch_area

        #test score of patch_area
        dis_tegood, indices = nn_patch_area.kneighbors(patch_area_test_good)
        dis_tegood = np.mean(dis_tegood, axis=1) * beta
        score_tegood_all = score_tegood_all + dis_tegood

        dis_telogical, indices = nn_patch_area.kneighbors(patch_area_test_logical)
        dis_telogical = np.mean(dis_telogical, axis=1) * beta
        score_telogical_all = score_telogical_all + dis_telogical

        dis_testru, indices = nn_patch_area.kneighbors(patch_area_test_structure)
        dis_testru = np.mean(dis_testru, axis=1) * beta
        score_testru_all = score_testru_all + dis_testru


        # test good histo score
        # use train_histo_data  to  assign a label to tegoo dataset
        dis_tegood, indices = nn_component_histo.kneighbors(tegood_histo_numpy)
        #mean over components of the same subimage
        dis_tegood = np.mean(dis_tegood, axis=1)*alpha/(train_histo_numpy.shape[1]*train_histo_numpy.shape[1])
        # the size of dis_tegood is [dataset_length]
        # the score is used for  result assessment
        score_tegood_all = score_tegood_all + dis_tegood


        # test logical histo score
        dis_telogical, indices = nn_component_histo.kneighbors(telogical_histo_numpy)
        dis_telogical = np.mean(dis_telogical, axis=1)*alpha/(train_histo_numpy.shape[1]*train_histo_numpy.shape[1])
        score_telogical_all = score_telogical_all + dis_telogical


        # test stru histo score
        dis_testru, indices = nn_component_histo.kneighbors(tstru_histo_numpy)
        dis_testru = np.mean(dis_testru, axis=1)*alpha/(train_histo_numpy.shape[1]*train_histo_numpy.shape[1])
        score_testru_all = score_testru_all + dis_testru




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
