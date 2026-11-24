source_filename = "dispatch.cpp"
target datalayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx26.0.0"

; Function Attrs: mustprogress ssp uwtable(sync)
define void @interpreted(ptr noundef %0, ptr noundef %1, ptr noundef %2, ptr noundef %3, i32 noundef %4, i32 noundef %5, float noundef %6, ptr nocapture noundef readonly %7, ptr nocapture noundef readonly %8) local_unnamed_addr #0 {
  %10 = alloca [5 x ptr], align 8
  %11 = alloca [4 x ptr], align 8
  %12 = sext i32 %5 to i64
  %13 = shl nsw i64 %12, 2
  %14 = tail call ptr @malloc(i64 noundef %13) #7
  %15 = mul nsw i32 %5, %4
  %16 = sext i32 %15 to i64
  %17 = shl nsw i64 %16, 2
  %18 = tail call ptr @malloc(i64 noundef %17) #7
  %19 = tail call ptr @malloc(i64 noundef %17) #7
  call void @llvm.lifetime.start.p0(i64 40, ptr nonnull %10) #8
  store ptr %0, ptr %10, align 8, !tbaa !6
  %20 = getelementptr inbounds nuw i8, ptr %10, i64 8
  store ptr %1, ptr %20, align 8, !tbaa !6
  %21 = getelementptr inbounds nuw i8, ptr %10, i64 16
  store ptr %14, ptr %21, align 8, !tbaa !6
  %22 = getelementptr inbounds nuw i8, ptr %10, i64 24
  store ptr %18, ptr %22, align 8, !tbaa !6
  %23 = getelementptr inbounds nuw i8, ptr %10, i64 32
  store ptr %19, ptr %23, align 8, !tbaa !6
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %11) #8
  store ptr %14, ptr %11, align 8, !tbaa !6
  %24 = getelementptr inbounds nuw i8, ptr %11, i64 8
  store ptr %18, ptr %24, align 8, !tbaa !6
  %25 = getelementptr inbounds nuw i8, ptr %11, i64 16
  store ptr %19, ptr %25, align 8, !tbaa !6
  %26 = getelementptr inbounds nuw i8, ptr %11, i64 24
  store ptr %3, ptr %26, align 8, !tbaa !6
  %27 = load ptr, ptr %7, align 8, !tbaa !11
  %28 = load i32, ptr %8, align 4, !tbaa !12
  %29 = sext i32 %28 to i64
  %30 = getelementptr inbounds [5 x ptr], ptr %10, i64 0, i64 %29
  %31 = load ptr, ptr %30, align 8, !tbaa !6
  %32 = getelementptr inbounds nuw i8, ptr %8, i64 4
  %33 = load i32, ptr %32, align 4, !tbaa !12
  %34 = sext i32 %33 to i64
  %35 = getelementptr inbounds [4 x ptr], ptr %11, i64 0, i64 %34
  %36 = load ptr, ptr %35, align 8, !tbaa !6
  tail call void %27(ptr noundef %31, ptr noundef %36, ptr noundef %14, ptr noundef %2, i32 noundef %4, i32 noundef %5, float noundef %6)
  %37 = getelementptr inbounds nuw i8, ptr %7, i64 8
  %38 = load ptr, ptr %37, align 8, !tbaa !11
  %39 = getelementptr inbounds nuw i8, ptr %8, i64 8
  %40 = load i32, ptr %39, align 4, !tbaa !12
  %41 = sext i32 %40 to i64
  %42 = getelementptr inbounds [5 x ptr], ptr %10, i64 0, i64 %41
  %43 = load ptr, ptr %42, align 8, !tbaa !6
  %44 = getelementptr inbounds nuw i8, ptr %8, i64 12
  %45 = load i32, ptr %44, align 4, !tbaa !12
  %46 = sext i32 %45 to i64
  %47 = getelementptr inbounds [4 x ptr], ptr %11, i64 0, i64 %46
  %48 = load ptr, ptr %47, align 8, !tbaa !6
  tail call void %38(ptr noundef %43, ptr noundef %48, ptr noundef %14, ptr noundef %2, i32 noundef %4, i32 noundef %5, float noundef %6)
  %49 = getelementptr inbounds nuw i8, ptr %7, i64 16
  %50 = load ptr, ptr %49, align 8, !tbaa !11
  %51 = getelementptr inbounds nuw i8, ptr %8, i64 16
  %52 = load i32, ptr %51, align 4, !tbaa !12
  %53 = sext i32 %52 to i64
  %54 = getelementptr inbounds [5 x ptr], ptr %10, i64 0, i64 %53
  %55 = load ptr, ptr %54, align 8, !tbaa !6
  %56 = getelementptr inbounds nuw i8, ptr %8, i64 20
  %57 = load i32, ptr %56, align 4, !tbaa !12
  %58 = sext i32 %57 to i64
  %59 = getelementptr inbounds [4 x ptr], ptr %11, i64 0, i64 %58
  %60 = load ptr, ptr %59, align 8, !tbaa !6
  tail call void %50(ptr noundef %55, ptr noundef %60, ptr noundef %14, ptr noundef %2, i32 noundef %4, i32 noundef %5, float noundef %6)
  %61 = getelementptr inbounds nuw i8, ptr %7, i64 24
  %62 = load ptr, ptr %61, align 8, !tbaa !11
  %63 = getelementptr inbounds nuw i8, ptr %8, i64 24
  %64 = load i32, ptr %63, align 4, !tbaa !12
  %65 = sext i32 %64 to i64
  %66 = getelementptr inbounds [5 x ptr], ptr %10, i64 0, i64 %65
  %67 = load ptr, ptr %66, align 8, !tbaa !6
  %68 = getelementptr inbounds nuw i8, ptr %8, i64 28
  %69 = load i32, ptr %68, align 4, !tbaa !12
  %70 = sext i32 %69 to i64
  %71 = getelementptr inbounds [4 x ptr], ptr %11, i64 0, i64 %70
  %72 = load ptr, ptr %71, align 8, !tbaa !6
  tail call void %62(ptr noundef %67, ptr noundef %72, ptr noundef %14, ptr noundef %2, i32 noundef %4, i32 noundef %5, float noundef %6)
  tail call void @free(ptr noundef %19)
  tail call void @free(ptr noundef %18)
  tail call void @free(ptr noundef %14)
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %11) #8
  call void @llvm.lifetime.end.p0(i64 40, ptr nonnull %10) #8
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite)
declare noalias noundef ptr @malloc(i64 noundef) local_unnamed_addr #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite)
declare void @free(ptr allocptr nocapture noundef) local_unnamed_addr #3

; Function Attrs: mustprogress nounwind ssp uwtable(sync)
define void @manual(ptr nocapture noundef readonly %0, ptr nocapture noundef readonly %1, ptr nocapture noundef readonly %2, ptr nocapture noundef writeonly %3, i32 noundef %4, i32 noundef %5, float noundef %6) local_unnamed_addr #4 {
  %8 = sext i32 %5 to i64
  %9 = shl nsw i64 %8, 2
  %10 = tail call ptr @malloc(i64 noundef %9) #7
  %11 = icmp sgt i32 %5, 0
  br i1 %11, label %.lr.ph.preheader, label %._crit_edge41

.lr.ph.preheader:                                 ; preds = %7
  %wide.trip.count = zext nneg i32 %5 to i64
  %min.iters.check = icmp ult i32 %5, 4
  br i1 %min.iters.check, label %.lr.ph.preheader56, label %vector.ph

vector.ph:                                        ; preds = %.lr.ph.preheader
  %n.vec = and i64 %wide.trip.count, 2147483644
  br label %vector.body

vector.body:                                      ; preds = %vector.body, %vector.ph
  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ]
  %12 = getelementptr inbounds nuw float, ptr %1, i64 %index
  %wide.load = load <4 x float>, ptr %12, align 4, !tbaa !14
  %13 = fcmp uge <4 x float> %wide.load, splat (float 0x3EB0C6F7A0000000)
  %.inv = fcmp ogt <4 x float> %wide.load, splat (float 1.000000e+00)
  %predphi = select <4 x i1> %.inv, <4 x float> splat (float 1.000000e+00), <4 x float> %wide.load
  %14 = tail call <4 x float> @llvm.log.v4f32(<4 x float> %predphi)
  %15 = select <4 x i1> %13, <4 x float> %14, <4 x float> splat (float 0xC02BA18AA0000000)
  %16 = getelementptr inbounds nuw float, ptr %10, i64 %index
  store <4 x float> %15, ptr %16, align 4, !tbaa !14
  %index.next = add nuw i64 %index, 4
  %17 = icmp eq i64 %index.next, %n.vec
  br i1 %17, label %middle.block, label %vector.body, !llvm.loop !16

middle.block:                                     ; preds = %vector.body
  %cmp.n = icmp eq i64 %n.vec, %wide.trip.count
  br i1 %cmp.n, label %.preheader36, label %.lr.ph.preheader56

.lr.ph.preheader56:                               ; preds = %.lr.ph.preheader, %middle.block
  %indvars.iv.ph = phi i64 [ 0, %.lr.ph.preheader ], [ %n.vec, %middle.block ]
  br label %.lr.ph

.preheader36:                                     ; preds = %.cont, %middle.block
  %18 = icmp slt i32 %4, 1
  br i1 %18, label %._crit_edge41, label %.preheader.us.preheader

.preheader.us.preheader:                          ; preds = %.preheader36
  %19 = zext nneg i32 %5 to i64
  %wide.trip.count52 = zext nneg i32 %4 to i64
  br label %.preheader.us

.preheader.us:                                    ; preds = %.preheader.us.preheader, %._crit_edge.us
  %indvars.iv49 = phi i64 [ 0, %.preheader.us.preheader ], [ %indvars.iv.next50, %._crit_edge.us ]
  %20 = mul nuw nsw i64 %indvars.iv49, %19
  %21 = getelementptr inbounds nuw i32, ptr %2, i64 %indvars.iv49
  br label %22

22:                                               ; preds = %.preheader.us, %.thread.us
  %indvars.iv44 = phi i64 [ 0, %.preheader.us ], [ %indvars.iv.next45, %.thread.us ]
  %23 = add nuw nsw i64 %indvars.iv44, %20
  %.not.us = icmp eq i64 %indvars.iv44, %indvars.iv49
  br i1 %.not.us, label %.thread.us, label %24

24:                                               ; preds = %22
  %25 = getelementptr inbounds nuw i32, ptr %2, i64 %indvars.iv44
  %26 = load i32, ptr %25, align 4, !tbaa !12
  %27 = load i32, ptr %21, align 4, !tbaa !12
  %28 = icmp eq i32 %26, %27
  %cond.fr.us = freeze i1 %28
  %spec.select.us = select i1 %cond.fr.us, float 0xC7847AE140000000, float 0.000000e+00
  br label %.thread.us

.thread.us:                                       ; preds = %24, %22
  %29 = phi float [ 0.000000e+00, %22 ], [ %spec.select.us, %24 ]
  %30 = getelementptr inbounds nuw float, ptr %0, i64 %23
  %31 = load float, ptr %30, align 4, !tbaa !14
  %32 = fdiv float %31, %6
  %33 = getelementptr inbounds nuw float, ptr %10, i64 %indvars.iv44
  %34 = load float, ptr %33, align 4, !tbaa !14
  %35 = fsub float %32, %34
  %36 = fadd float %29, %35
  %37 = getelementptr inbounds nuw float, ptr %3, i64 %23
  store float %36, ptr %37, align 4, !tbaa !14
  %indvars.iv.next45 = add nuw nsw i64 %indvars.iv44, 1
  %exitcond48.not = icmp eq i64 %indvars.iv.next45, %19
  br i1 %exitcond48.not, label %._crit_edge.us, label %22, !llvm.loop !20

._crit_edge.us:                                   ; preds = %.thread.us
  %indvars.iv.next50 = add nuw nsw i64 %indvars.iv49, 1
  %exitcond53.not = icmp eq i64 %indvars.iv.next50, %wide.trip.count52
  br i1 %exitcond53.not, label %._crit_edge41, label %.preheader.us, !llvm.loop !21

.lr.ph:                                           ; preds = %.lr.ph.preheader56, %.cont
  %indvars.iv = phi i64 [ %indvars.iv.next, %.cont ], [ %indvars.iv.ph, %.lr.ph.preheader56 ]
  %38 = getelementptr inbounds nuw float, ptr %1, i64 %indvars.iv
  %39 = load float, ptr %38, align 4, !tbaa !14
  %40 = fcmp olt float %39, 0x3EB0C6F7A0000000
  br i1 %40, label %.cont, label %.else

.else:                                            ; preds = %.lr.ph
  %41 = fcmp ogt float %39, 1.000000e+00
  br i1 %41, label %.cont, label %.else.else

.else.else:                                       ; preds = %.else
  br label %.cont

.cont:                                            ; preds = %.else.else, %.else, %.lr.ph
  %42 = phi float [ 0x3EB0C6F7A0000000, %.lr.ph ], [ 1.000000e+00, %.else ], [ %39, %.else.else ]
  %43 = tail call float @llvm.log.f32(float %42)
  %44 = getelementptr inbounds nuw float, ptr %10, i64 %indvars.iv
  store float %43, ptr %44, align 4, !tbaa !14
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %.preheader36, label %.lr.ph, !llvm.loop !22

._crit_edge41:                                    ; preds = %._crit_edge.us, %.preheader36, %7
  tail call void @free(ptr noundef %10)
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.log.f32(float) #5

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare <4 x float> @llvm.log.v4f32(<4 x float>) #6

attributes #0 = { mustprogress ssp uwtable(sync) "frame-pointer"="non-leaf" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="apple-m1" "target-features"="+aes,+altnzcv,+bti,+ccdp,+ccidx,+complxnum,+crc,+dit,+dotprod,+flagm,+fp-armv8,+fp16fml,+fptoint,+fullfp16,+jsconv,+lse,+neon,+pauth,+perfmon,+predres,+ras,+rcpc,+rdm,+sb,+sha2,+sha3,+specrestrict,+ssbs,+v8.1a,+v8.2a,+v8.3a,+v8.4a,+v8.5a,+v8a,+zcm,+zcz" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite) "alloc-family"="malloc" "frame-pointer"="non-leaf" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="apple-m1" "target-features"="+aes,+altnzcv,+bti,+ccdp,+ccidx,+complxnum,+crc,+dit,+dotprod,+flagm,+fp-armv8,+fp16fml,+fptoint,+fullfp16,+jsconv,+lse,+neon,+pauth,+perfmon,+predres,+ras,+rcpc,+rdm,+sb,+sha2,+sha3,+specrestrict,+ssbs,+v8.1a,+v8.2a,+v8.3a,+v8.4a,+v8.5a,+v8a,+zcm,+zcz" }
attributes #3 = { mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite) "alloc-family"="malloc" "frame-pointer"="non-leaf" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="apple-m1" "target-features"="+aes,+altnzcv,+bti,+ccdp,+ccidx,+complxnum,+crc,+dit,+dotprod,+flagm,+fp-armv8,+fp16fml,+fptoint,+fullfp16,+jsconv,+lse,+neon,+pauth,+perfmon,+predres,+ras,+rcpc,+rdm,+sb,+sha2,+sha3,+specrestrict,+ssbs,+v8.1a,+v8.2a,+v8.3a,+v8.4a,+v8.5a,+v8a,+zcm,+zcz" }
attributes #4 = { mustprogress nounwind ssp uwtable(sync) "frame-pointer"="non-leaf" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="apple-m1" "target-features"="+aes,+altnzcv,+bti,+ccdp,+ccidx,+complxnum,+crc,+dit,+dotprod,+flagm,+fp-armv8,+fp16fml,+fptoint,+fullfp16,+jsconv,+lse,+neon,+pauth,+perfmon,+predres,+ras,+rcpc,+rdm,+sb,+sha2,+sha3,+specrestrict,+ssbs,+v8.1a,+v8.2a,+v8.3a,+v8.4a,+v8.5a,+v8a,+zcm,+zcz" }
attributes #5 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #6 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #7 = { allocsize(0) }
attributes #8 = { nounwind }

!llvm.module.flags = !{!0, !1, !2, !3, !4}
!llvm.ident = !{!5}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 0]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 8, !"PIC Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 1}
!4 = !{i32 7, !"frame-pointer", i32 1}
!5 = !{!"Apple clang version 17.0.0 (clang-1700.3.19.1)"}
!6 = !{!7, !7, i64 0}
!7 = !{!"p1 float", !8, i64 0}
!8 = !{!"any pointer", !9, i64 0}
!9 = !{!"omnipotent char", !10, i64 0}
!10 = !{!"Simple C++ TBAA"}
!11 = !{!8, !8, i64 0}
!12 = !{!13, !13, i64 0}
!13 = !{!"int", !9, i64 0}
!14 = !{!15, !15, i64 0}
!15 = !{!"float", !9, i64 0}
!16 = distinct !{!16, !17, !18, !19}
!17 = !{!"llvm.loop.mustprogress"}
!18 = !{!"llvm.loop.isvectorized", i32 1}
!19 = !{!"llvm.loop.unroll.runtime.disable"}
!20 = distinct !{!20, !17}
!21 = distinct !{!21, !17}
!22 = distinct !{!22, !17, !19, !18}
