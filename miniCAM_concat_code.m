% Script to compile and concatenate behavioral video clips from within a
% recording (i.e., multiple videos within a single recording session as produced
% by default by UCLA miniscope DAQ)
%
% Note: this script assumes your behavioral videos directory is organized
% in the following format:
% ...animal/session_date/trials_times/devices/videos. This organization can
% be set up in the miniscope software userConfig files
%

%% 
clc;clear;

%you need the natsort package to naturally sort the trial times - download
%and add path below:
addpath('//penc8.rc.int.colorado.edu/DonaldsonLab/Sheeran/code/matlab/natsort') %load natsort fxns


%% 

%choose time folder (e.g., "11_34_19") corresponding to your trial and
%set as cd
cd(uigetdir);
folder = cd

%get into the folder w the minicam videos
d = dir; %next four lines are just getting into your exp_id folder, no matter what the name is (so long as there is only one exp_id folder, which there should be)
real_dir = d(~ismember({d.name},{'.','..'}));
exp_id = real_dir.name;
trial = cd(exp_id);

%create new subfolder under date folder to compile all minicam trial
%videos into
%mkdir minicam1_compiled
mkdir minicam2_compiled

exp = cd('MiniCam2'); %exp = cd('MiniCam1');
%compile folder's video files into a list 
files = dir('*.avi');
LIST = {};
clear indx

for k = 1:length(files)
    LIST {k} = files(k).name;
    indx(k) = k;
end

prefix = '0'; %first digit corresponds to loop iteration

%rename each file
for I = 1:length(indx)
    id = indx(I); 
    
    %determine what new file name will be and rewrite
   
    [~, f,ext] = fileparts(files(id).name);
    rename = strcat(prefix,'_',f,ext) ; %define new file name
    movefile(files(id).name, rename); %overwrite existing file name
end
    
%save copies of all the newly named videos in the new minicam_compiled folder
%copyfile *.avi ../minicam1_compiled
copyfile *.avi ../minicam2_compiled

%re-set directory back to the date folder to move forward with code
cd(exp);

%%
%change directory to the folder containing newly compiled minicam files
cd('minicam2_compiled'); 
%cd('minicam1_compiled');

%create list of all file names
myFiles = dir('*.avi'); %gets all avi files in struct
for j = 1:length(myFiles) %place avi file names into list
        file_list {j} = myFiles(j).name;
        indx(j) = j;
end

%reorder file names so they are concatenated in correct order
sortedFiles = natsortfiles(file_list);

%% CONCATENATE VIDEOS
videoList = [];  

for f = 1:length(sortedFiles)
    videoList{f} = fullfile(cd, sortedFiles(f));
end

% create output in seperate folder (to avoid accidentally using it as input)
mkdir('output');
outputVideo = VideoWriter(fullfile(cd,'output/mergedVideo.avi'));

% if all clips are from the same source/have the same specifications
% just initialize with the settings of the first video in videoList
inputVideo_init = VideoReader(videoList{1}{1}); % first video
outputVideo.FrameRate = inputVideo_init.FrameRate;

open(outputVideo) % >> open stream
% iterate over all videos you want to merge (e.g. in videoList)
for i = 1:length(videoList)
    % select i-th clip (assumes they are in order in this list!)
    inputVideo = VideoReader(videoList{i}{1});
    % -- stream your inputVideo into an outputVideo
    while hasFrame(inputVideo)
        writeVideo(outputVideo, readFrame(inputVideo));
    end
end
close(outputVideo) % << close after having iterated through all videos