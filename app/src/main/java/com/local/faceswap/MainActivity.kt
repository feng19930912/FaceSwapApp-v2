package com.local.faceswap

import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

class MainActivity : AppCompatActivity() {
    private lateinit var tvStatus: TextView
    private lateinit var btnImport: Button
    private lateinit var btnSelectFace: Button
    private lateinit var btnSelectVideo: Button
    private lateinit var btnStart: Button

    private var modelsReady = false

    private val pickModels = registerForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (uris == null || uris.isEmpty()) return@registerForActivityResult
        
        tvStatus.text = "正在导入模型，请稍候..."
        btnImport.isEnabled = false
        
        lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val destDir = File(filesDir, "models")
                    if (!destDir.exists()) destDir.mkdirs()

                    for (uri in uris) {
                        val originalName = getFileName(uri) ?: "unknown.onnx"
                        var targetName = originalName
                        if (originalName == "inswapper_128.onnx") {
                            targetName = "inswapper_128_fp16.onnx"
                        }

                        val destFile = File(destDir, targetName)
                        contentResolver.openInputStream(uri)?.use { input ->
                            FileOutputStream(destFile).use { output ->
                                input.copyTo(output, 1 shl 20)
                            }
                        }
                    }
                }
                
                val report = withContext(Dispatchers.IO) {
                    ModelTester.testLoad(this@MainActivity)
                }
                tvStatus.text = report
                
                modelsReady = ModelDownloader.isDownloaded(this@MainActivity)
                if (modelsReady) {
                    btnSelectFace.isEnabled = true
                    btnSelectVideo.isEnabled = true
                    tvStatus.text = "$report\n\n准备就绪！可以选照片和视频了。"
                } else {
                    tvStatus.text = "校验失败，请确保选对了3个模型文件。\n\n$report"
                }

            } catch (e: Throwable) {
                tvStatus.text = "导入出错：${e.message}"
            } finally {
                btnImport.isEnabled = true
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        
        tvStatus = findViewById(R.id.tvStatus)
        btnImport = findViewById(R.id.btnImport)
        btnSelectFace = findViewById(R.id.btnSelectFace)
        btnSelectVideo = findViewById(R.id.btnSelectVideo)
        btnStart = findViewById(R.id.btnStart)

        if (ModelDownloader.isDownloaded(this)) {
            modelsReady = true
            btnSelectFace.isEnabled = true
            btnSelectVideo.isEnabled = true
            tvStatus.text = "模型已就绪！请选择照片和视频。"
        }

        btnImport.setOnClickListener {
            pickModels.launch("*/*")
        }

        btnSelectFace.setOnClickListener {
            // 留空，下一批写
        }
        btnSelectVideo.setOnClickListener {
            // 留空，下一批写
        }
        btnStart.setOnClickListener {
            // 留空
        }
    }

    private fun getFileName(uri: Uri): String? {
        var result: String? = null
        if (uri.scheme == "content") {
            val cursor = contentResolver.query(uri, null, null, null, null)
            try {
                if (cursor != null && cursor.moveToFirst()) {
                    val index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (index != -1) {
                        result = cursor.getString(index)
                    }
                }
            } finally {
                cursor?.close()
            }
        }
        if (result == null) {
            result = uri.path
            val cut = result?.lastIndexOf('/') ?: -1
            if (cut != -1) {
                result = result?.substring(cut + 1)
            }
        }
        return result
    }
}
