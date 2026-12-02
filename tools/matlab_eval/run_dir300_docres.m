% run_dir300_docres.m - official-protocol DIR300 metrics (MS-SSIM, LD, AD) for our saved DocRes outputs.
%
% Not run by us (no MATLAB license); provided for anyone who has MATLAB. Fetch the protocol sources into this
% folder first, as described in README.md:
%   MS-SSIM + LD : DocGeoNet ssim_ld_eval_DIR300.m + evalUnwarp.m  (github.com/fh2019ustc/DocGeoNet @ ead1d371)
%                  grey-scale, GT resized to 598,400 px area (imresize default = bicubic), prediction resized to GT size
%   AD           : PaperEdge evalAlignedUnwarp.m + alignLD.m + siftFlow.m (github.com/cvlab-stonybrook/PaperEdge @ 3647958e)
%   SIFT flow    : Ce Liu, https://people.csail.mit.edu/celiu/SIFTflow/SIFTflow.zip
%
% Run from the repository root:
%   matlab -batch "run('tools/matlab_eval/run_dir300_docres.m')"
% Output: results/02_benchmark/dir300/matlab_metrics.csv and matlab_summary.txt

here = fileparts(mfilename('fullpath'));
root = fullfile(here, '..', '..');
addpath(genpath(fullfile(here, 'SIFTflow')));
addpath(fullfile(here, 'paperedge'));   % evalAlignedUnwarp, alignLD, siftFlow (its evalUnwarp is shadowed below)
addpath(fullfile(here, 'docgeonet'));   % added last => its evalUnwarp.m takes precedence (official DIR300 interface)
fprintf('evalUnwarp used: %s\n', which('evalUnwarp'));

pred_dir = fullfile(root, 'results', '02_benchmark', 'dir300', 'images');   % <id>_docres.png
gt_dir   = fullfile(root, 'datasets', 'eval', 'dir300');                  % <id>_gt.png
out_csv  = fullfile(root, 'results', '02_benchmark', 'dir300', 'matlab_metrics.csv');

tarea = 598400;
N = 300;
res = nan(N, 4);   % id, ms, ld, ad
fid = fopen(out_csv, 'w'); fprintf(fid, 'id,msssim,ld,ad\n');
for i = 1:N
    A0  = imread(fullfile(pred_dir, sprintf('%d_docres.png', i)));
    R0  = imread(fullfile(gt_dir,   sprintf('%d_gt.png', i)));
    % --- DocGeoNet DIR300 interface (MS-SSIM, LD)
    A1 = rgb2gray(A0); ref = rgb2gray(R0);
    b = sqrt(tarea / size(ref,1) / size(ref,2));
    ref = imresize(ref, b);
    A1 = imresize(A1, [size(ref,1), size(ref,2)]);
    [ms, ld] = evalUnwarp(A1, ref);
    % --- PaperEdge aligned distortion (AD); does its own grey-scale + resize
    [~, ad] = evalAlignedUnwarp(A0, R0);
    res(i, :) = [i, ms, ld, ad];
    fprintf(fid, '%d,%.6f,%.6f,%.6f\n', i, ms, ld, ad);
    fprintf('%3d  MS-SSIM %.4f  LD %.3f  AD %.4f\n', i, ms, ld, ad);
end
fclose(fid);
m = mean(res(:, 2:4), 1);
s = sprintf('N=%d  MS-SSIM %.4f  LD %.4f  AD %.4f  (paper: 0.6264 / 6.83 / 0.241)  MATLAB %s', N, m(1), m(2), m(3), version);
disp(s);
fid = fopen(fullfile(root, 'results', '02_benchmark', 'dir300', 'matlab_summary.txt'), 'w'); fprintf(fid, '%s\n', s); fclose(fid);
