package com.oncosense.controller;


import com.oncosense.model.PredictionResponse;
import com.oncosense.service.PredictionService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

/**
 * REST Controller — exposes /api/* endpoints used by the JS frontend.
 */
@RestController
@RequestMapping("/api")
@CrossOrigin(origins = "*")
public class PredictionController {

    @Autowired
    private PredictionService predictionService;

    // ── Health check ──────────────────────────────────────────
    @GetMapping("/health")
    public ResponseEntity<String> health() {
        return ResponseEntity.ok("{\"status\":\"ok\",\"service\":\"OncoSense Java Gateway\"}");
    }

    /**
     * Main prediction endpoint.
     * Accepts multipart form data:
     *   - image       : mammogram file (optional)
     *   - patientData : JSON string with structured clinical features
     */
    @PostMapping(value = "/predict", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<PredictionResponse> predict(
            @RequestPart(value = "image", required = false) MultipartFile image,
            @RequestPart(value = "patientData", required = false) String patientData) {

        try {
            PredictionResponse response = predictionService.analyse(image, patientData);
            return ResponseEntity.ok(response);
        } catch (Exception e) {
            PredictionResponse err = new PredictionResponse();
            err.setSuccess(false);
            err.setError("Internal server error: " + e.getMessage());
            return ResponseEntity.internalServerError().body(err);
        }
    }

    // ── Trigger model re-training (admin) ─────────────────────
    @PostMapping("/train")
    public ResponseEntity<String> retrain() {
        String result = predictionService.triggerRetraining();
        return ResponseEntity.ok(result);
    }
}
