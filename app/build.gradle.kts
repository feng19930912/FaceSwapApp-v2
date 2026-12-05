plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.local.faceswap"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.local.faceswap"
        minSdk = 26
        targetSdk = 34
        
        // 🌟 自动版本号：用“距 1970 年的分钟数”做版本号
        // 只要间隔超过 1 分钟打包，版本号就一定比上一次大，可以直接覆盖安装
        val stamp = (System.currentTimeMillis() / 60000L).toInt()
        versionCode = stamp
        versionName = "1.0.$stamp"
        
        ndk { abiFilters += listOf("arm64-v8a") }
    }

    // 🌟 固定签名：只要签名文件一致，不管打包多少次，签名都不变
    signingConfigs {
        create("fixed") {
            storeFile = file("faceswap-debug.jks") // 放在 app/ 目录下
            storePassword = "faceswap123"
            keyAlias = "faceswap"
            keyPassword = "faceswap123"
        }
    }

    buildTypes {
        debug {
            signingConfig = signingConfigs.getByName("fixed")
        }
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("fixed")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    implementation("com.google.mlkit:face-detection:16.1.7")
    implementation("androidx.core:core-ktx:1.12.0")
    implementation("androidx.appcompat:appcompat:1.6.1")
    implementation("com.google.android.material:material:1.11.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.17.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3")
}
