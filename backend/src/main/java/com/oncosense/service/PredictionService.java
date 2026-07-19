package com.oncosense.service;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.oncosense.model.PredictionResponse;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import java.io.*;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.UUID;

/**
 * Forwards multipart data to the Python Flask ML API.
 */
@Service
public class PredictionService {

    @Value("${ml.api.url:http://localhost:5000}")
    private String mlApiUrl;

    private final ObjectMapper mapper = new ObjectMapper();

    public PredictionResponse analyse(MultipartFile image, String patientData) throws Exception {
        String boundary = "----Boundary" + UUID.randomUUID().toString().replace("-", "");
        URL url = new URL(mlApiUrl + "/api/predict");
        HttpURLConnection conn = (HttpURLConnection) url.openConnection();
        conn.setRequestMethod("POST");
        conn.setDoOutput(true);
        conn.setRequestProperty("Content-Type", "multipart/form-data; boundary=" + boundary);
        conn.setConnectTimeout(30_000);
        conn.setReadTimeout(60_000);

        try (OutputStream out = conn.getOutputStream()) {
            // patient data part
            String pd = (patientData != null && !patientData.isBlank()) ? patientData : "{}";
            writeFormField(out, boundary, "patientData", pd);

            // image part (optional)
            if (image != null && !image.isEmpty()) {
                writeFilePart(out, boundary, "image", image.getOriginalFilename(),
                        image.getContentType(), image.getBytes());
            }

            // close
            out.write(("\r\n--" + boundary + "--\r\n").getBytes(StandardCharsets.UTF_8));
        }

        int status = conn.getResponseCode();
        InputStream is = (status < 400) ? conn.getInputStream() : conn.getErrorStream();
        String body = new String(is.readAllBytes(), StandardCharsets.UTF_8);

        JsonNode root = mapper.readTree(body);
        PredictionResponse resp = new PredictionResponse();
        resp.setSuccess(root.path("success").asBoolean(false));

        if (resp.isSuccess()) {
            JsonNode r = root.path("result");
            resp.setClassification(r.path("classification").asText());
            resp.setIsMalignant(r.path("isMalignant").asBoolean());
            resp.setConfidence(r.path("confidence").asDouble());
            resp.setStage(r.path("stage").asText());
            resp.setTumorLocation(r.path("tumorLocation").asText());
            resp.setBiRads(r.path("biRads").asText());
            resp.setCnnFinding(r.path("cnnFinding").asText());
            resp.setRecommendation(r.path("recommendation").asText());
        } else {
            resp.setError(root.path("error").asText("Unknown error from ML API"));
        }
        return resp;
    }

    public String triggerRetraining() {
        try {
            URL url = new URL(mlApiUrl + "/api/train");
            HttpURLConnection conn = (HttpURLConnection) url.openConnection();
            conn.setRequestMethod("POST");
            conn.setConnectTimeout(10_000);
            conn.setReadTimeout(300_000);
            int code = conn.getResponseCode();
            return new String(conn.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        } catch (Exception e) {
            return "{\"error\":\"" + e.getMessage() + "\"}";
        }
    }

    // ── Helpers ──────────────────────────────────────────────

    private void writeFormField(OutputStream out, String boundary, String name, String value) throws IOException {
        String header = "--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + name + "\"\r\n\r\n";
        out.write(header.getBytes(StandardCharsets.UTF_8));
        out.write(value.getBytes(StandardCharsets.UTF_8));
        out.write("\r\n".getBytes(StandardCharsets.UTF_8));
    }

    private void writeFilePart(OutputStream out, String boundary,
                               String fieldName, String fileName,
                               String contentType, byte[] data) throws IOException {
        String header = "--" + boundary + "\r\n"
                + "Content-Disposition: form-data; name=\"" + fieldName
                + "\"; filename=\"" + fileName + "\"\r\n"
                + "Content-Type: " + contentType + "\r\n\r\n";
        out.write(header.getBytes(StandardCharsets.UTF_8));
        out.write(data);
        out.write("\r\n".getBytes(StandardCharsets.UTF_8));
    }
}
