'use strict';
 
let currentSlide = 0;
let uploadedImage = null;
 
// ================= NAVIGATION =================
function goToSlide(idx) {
  const slides = document.querySelectorAll('.slide');
  const tabs   = document.querySelectorAll('.nav-tab');
 
  slides[currentSlide].classList.remove('active');
  tabs[currentSlide].classList.remove('active');
 
  currentSlide = idx;
 
  slides[currentSlide].classList.add('active');
  tabs[currentSlide].classList.add('active');
 
  window.scrollTo({ top: 0, behavior: 'smooth' });
  document.getElementById('navTabs').classList.remove('open');
}
 
// FIX 1: expose to window BEFORE DOM ready so onclick="goToSlide(5)" in
// HTML buttons works immediately when the page loads
window.goToSlide  = goToSlide;
 
document.querySelectorAll('.nav-tab').forEach(function(tab, i) {
  tab.addEventListener('click', function() { goToSlide(i); });
});
 
document.getElementById('hamburger').addEventListener('click', function() {
  document.getElementById('navTabs').classList.toggle('open');
});
 
 
// ================= IMAGE UPLOAD =================
var uploadZone   = document.getElementById('uploadZone');
var imageInput   = document.getElementById('imageInput');
var imagePreview = document.getElementById('imagePreview');
var previewBox   = document.getElementById('imagePreviewBox');
var removeBtn    = document.getElementById('removeImage');
 
uploadZone.addEventListener('click', function() { imageInput.click(); });
 
imageInput.addEventListener('change', function(e) {
  var file = e.target.files[0];
  if (file) handleImage(file);
});
 
uploadZone.addEventListener('dragover', function(e) {
  e.preventDefault();
  uploadZone.style.borderColor = '#e84c78';
});
 
uploadZone.addEventListener('dragleave', function() {
  uploadZone.style.borderColor = '';
});
 
uploadZone.addEventListener('drop', function(e) {
  e.preventDefault();
  uploadZone.style.borderColor = '';
  var file = e.dataTransfer.files[0];
  if (file) handleImage(file);
});
 
removeBtn.addEventListener('click', function() {
  uploadedImage = null;
  imageInput.value = '';
  previewBox.style.display = 'none';
  uploadZone.style.display = '';
  document.getElementById('resultsSection').style.display = 'none';
});
 
function handleImage(file) {
  var allowed = ['image/jpeg', 'image/png', 'image/bmp'];
  if (!allowed.includes(file.type)) {
    showError('Please upload a JPG or PNG mammogram image.');
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    showError('File too large. Maximum size is 20 MB.');
    return;
  }
 
  uploadedImage = file;
  var reader = new FileReader();
  reader.onload = function(e) {
    imagePreview.src = e.target.result;
    uploadZone.style.display = 'none';
    previewBox.style.display = '';
  };
  reader.readAsDataURL(file);
}
 
 
// ================= ANALYSIS =================
async function runAnalysis() {
  clearError();
 
  if (!uploadedImage) {
    showError('Please upload a mammogram image first.');
    return;
  }
 
  var btn   = document.getElementById('analyseBtn');
  var inner = btn.querySelector('.btn-inner');
  btn.disabled = true;
  if (inner) inner.textContent = 'Analysing...';
  else btn.textContent = 'Analysing...';
 
  try {
    var formData = new FormData();
    formData.append('file', uploadedImage);
 
    var res = await fetch('http://127.0.0.1:5000/api/predict', {
      method: 'POST',
      body: formData
    });
 
    var rawText = await res.text();
    console.log('Flask response [' + res.status + ']:', rawText);
 
    var data;
    try {
      data = JSON.parse(rawText);
    } catch(e) {
      throw new Error('Flask returned invalid JSON: ' + rawText.substring(0, 200));
    }
 
    if (!res.ok || data.error) {
      throw new Error(data.error || 'Server error ' + res.status);
    }
 
    var gradcamURL = 'http://127.0.0.1:5000/static/gradcam.jpg?t=' + Date.now();
    renderResults(data, gradcamURL);
    document.getElementById('resultsSection').style.display = '';
 
  } catch (err) {
    console.error('Analysis error:', err);
    showError('Error: ' + err.message);
  } finally {
    btn.disabled = false;
    if (inner) inner.textContent = 'Analyse with OncoSense AI';
    else btn.textContent = 'Analyse with OncoSense AI';
  }
}
 
window.runAnalysis = runAnalysis;
 
 
// ================= RESULTS =================
function renderResults(data, gradcamURL) {
  var isMalignant = data.prediction === 'Malignant';
  var confidence  = Math.round(data.confidence);
 
  document.getElementById('resultMain').innerHTML =
    '<div class="result-verdict ' + (isMalignant ? 'malignant' : 'benign') + '">' +
      '<div class="verdict-icon">' + (isMalignant ? 'Warning' : 'Clear') + '</div>' +
      '<div class="verdict-label ' + (isMalignant ? 'malignant' : 'benign') + '">' + data.prediction + '</div>' +
      
    '</div>' +
    '<div class="detail-chip">' +
      '<label>BI-RADS Classification</label>' +
      '<div class="detail-value" style="font-size:1.1rem">' + data.birads + '</div>' +
    '</div>' +
    '<div class="detail-chip">' +
      '<label>Cancer Stage</label>' +
      '<div class="detail-value">' + data.stage + '</div>' +
    '</div>';
 
  
 
  var action = isMalignant
    ? 'Urgent referral to oncologist. Schedule biopsy and MRI immediately.'
    : 'Routine follow-up in 6 months. Continue monthly self-exams.';
 
  // FIX 2: onerror inline handler had single quotes inside single-quoted
  // attribute value which broke JS parsing. Use a separate function instead.
  var detailHTML =
    '<div class="result-detail-row">' +
      '<div class="detail-chip">' +
        '<label>Grad-CAM Heatmap</label>' +
        '<img id="gradcamImg" src="' + gradcamURL + '" ' +
          'style="width:100%;max-width:400px;border-radius:10px;margin-top:8px" ' +
          'alt="Grad-CAM heatmap" />' +
      '</div>' +
      '<div class="detail-chip">' +
        '<label>Recommended Action</label>' +
        '<div class="detail-value" style="font-size:0.88rem;line-height:1.5">' + action + '</div>' +
      '</div>' +
      '<div class="detail-chip">' +
        '<a href="http://127.0.0.1:5000/download-report" target="_blank" style="text-decoration:none">' +
          '<button class="btn-primary" style="width:100%;margin-top:8px">Download PDF Report</button>' +
        '</a>' +
      '</div>' +
    '</div>';
 
  document.getElementById('resultDetails').innerHTML = detailHTML;
 
  // FIX 3: attach onerror via JS after setting innerHTML, not inline
  var gradcamImg = document.getElementById('gradcamImg');
  if (gradcamImg) {
    gradcamImg.onerror = function() {
      this.style.display = 'none';
    };
  }
}
 
 
// ================= HELPERS =================
function showError(msg) {
  var el = document.getElementById('formError');
  if (el) { el.textContent = msg; el.style.display = ''; }
  else alert(msg);
}
 
function clearError() {
  var el = document.getElementById('formError');
  if (el) { el.textContent = ''; el.style.display = 'none'; }
}
 
function resetForm() {
  document.getElementById('resultsSection').style.display = 'none';
  removeBtn.click();
  document.getElementById('slide-5').scrollIntoView({ behavior: 'smooth', block: 'start' });
}
 
window.resetForm = resetForm;
 
 
// ================= INIT =================
goToSlide(0);